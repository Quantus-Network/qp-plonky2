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

theorem publicBatchWrapper86_f12711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 35) = a (.wire 79 43) * a (.virt 15671) := by
  have c40527 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40528 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40529 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_8
  simp only [← c40527, ← c40528, ← c40529] at e_653_8
  have hr := e_653_8
  linear_combination hr

theorem publicBatchWrapper86_f12712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 39) = a (.wire 79 43) * a (.virt 15672) := by
  have c40530 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40531 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40532 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_9
  simp only [← c40530, ← c40531, ← c40532] at e_653_9
  have hr := e_653_9
  linear_combination hr

theorem publicBatchWrapper86_f12713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 43) = a (.wire 79 43) * a (.virt 15673) := by
  have c40533 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40534 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40535 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_10
  simp only [← c40533, ← c40534, ← c40535] at e_653_10
  have hr := e_653_10
  linear_combination hr

theorem publicBatchWrapper86_f12714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 47) = a (.wire 79 43) * a (.virt 15674) := by
  have c40536 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40537 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40538 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_11
  simp only [← c40536, ← c40537, ← c40538] at e_653_11
  have hr := e_653_11
  linear_combination hr

theorem publicBatchWrapper86_f12715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 51) = a (.wire 79 43) * a (.virt 15676) := by
  have c40539 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40540 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40541 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_12
  simp only [← c40539, ← c40540, ← c40541] at e_653_12
  have hr := e_653_12
  linear_combination hr

theorem publicBatchWrapper86_f12716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 55) = a (.wire 79 43) * a (.virt 15677) := by
  have c40542 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40543 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40544 := (publicBatchWrapper86_copies1267 a h).1
  have e_653_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_13
  simp only [← c40542, ← c40543, ← c40544] at e_653_13
  have hr := e_653_13
  linear_combination hr

theorem publicBatchWrapper86_f12717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 59) = a (.wire 79 43) * a (.virt 15678) := by
  have c40545 := (publicBatchWrapper86_copies1267 a h).2.1
  have c40546 := (publicBatchWrapper86_copies1267 a h).2.2.1
  have c40547 := (publicBatchWrapper86_copies1267 a h).2.2.2.1
  have e_653_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_14
  simp only [← c40545, ← c40546, ← c40547] at e_653_14
  have hr := e_653_14
  linear_combination hr

theorem publicBatchWrapper86_f12718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 63) = a (.wire 79 43) * a (.virt 15679) := by
  have c40548 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.1
  have c40549 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.1
  have c40550 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.1
  have e_653_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_15
  simp only [← c40548, ← c40549, ← c40550] at e_653_15
  have hr := e_653_15
  linear_combination hr

theorem publicBatchWrapper86_f12719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 67) = a (.wire 79 43) * a (.virt 15681) := by
  have c40551 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.1
  have c40552 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.1
  have c40553 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.1
  have e_653_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_16
  simp only [← c40551, ← c40552, ← c40553] at e_653_16
  have hr := e_653_16
  linear_combination hr

theorem publicBatchWrapper86_f12720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 71) = a (.wire 79 43) * a (.virt 15682) := by
  have c40554 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40555 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40556 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_17
  simp only [← c40554, ← c40555, ← c40556] at e_653_17
  have hr := e_653_17
  linear_combination hr

theorem publicBatchWrapper86_f12721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 75) = a (.wire 79 43) * a (.virt 15683) := by
  have c40557 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40558 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40559 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_18
  simp only [← c40557, ← c40558, ← c40559] at e_653_18
  have hr := e_653_18
  linear_combination hr

theorem publicBatchWrapper86_f12722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 79) = a (.wire 79 43) * a (.virt 15684) := by
  have c40560 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40561 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40562 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_19
  simp only [← c40560, ← c40561, ← c40562] at e_653_19
  have hr := e_653_19
  linear_combination hr

theorem publicBatchWrapper86_f12723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 3) = a (.wire 79 43) * a (.virt 15686) := by
  have c40563 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40564 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40565 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_0
  simp only [← c40563, ← c40564, ← c40565] at e_654_0
  have hr := e_654_0
  linear_combination hr

theorem publicBatchWrapper86_f12724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 7) = a (.wire 79 43) * a (.virt 15687) := by
  have c40566 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40567 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40568 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_1
  simp only [← c40566, ← c40567, ← c40568] at e_654_1
  have hr := e_654_1
  linear_combination hr

theorem publicBatchWrapper86_f12725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 11) = a (.wire 79 43) * a (.virt 15688) := by
  have c40569 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40570 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40571 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_2
  simp only [← c40569, ← c40570, ← c40571] at e_654_2
  have hr := e_654_2
  linear_combination hr

theorem publicBatchWrapper86_f12726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 15) = a (.wire 79 43) * a (.virt 15689) := by
  have c40572 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40573 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40574 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_3
  simp only [← c40572, ← c40573, ← c40574] at e_654_3
  have hr := e_654_3
  linear_combination hr

theorem publicBatchWrapper86_f12727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 19) = a (.wire 79 43) * a (.virt 15691) := by
  have c40575 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40576 := (publicBatchWrapper86_copies1268 a h).1
  have c40577 := (publicBatchWrapper86_copies1268 a h).2.1
  have e_654_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_4
  simp only [← c40575, ← c40576, ← c40577] at e_654_4
  have hr := e_654_4
  linear_combination hr

theorem publicBatchWrapper86_f12728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 23) = a (.wire 79 43) * a (.virt 15692) := by
  have c40578 := (publicBatchWrapper86_copies1268 a h).2.2.1
  have c40579 := (publicBatchWrapper86_copies1268 a h).2.2.2.1
  have c40580 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.1
  have e_654_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_5
  simp only [← c40578, ← c40579, ← c40580] at e_654_5
  have hr := e_654_5
  linear_combination hr

theorem publicBatchWrapper86_f12729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 27) = a (.wire 79 43) * a (.virt 15693) := by
  have c40581 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.1
  have c40582 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.1
  have c40583 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.1
  have e_654_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_6
  simp only [← c40581, ← c40582, ← c40583] at e_654_6
  have hr := e_654_6
  linear_combination hr

theorem publicBatchWrapper86_f12730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 31) = a (.wire 79 43) * a (.virt 15694) := by
  have c40584 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.1
  have c40585 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.1
  have c40586 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_654_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_7
  simp only [← c40584, ← c40585, ← c40586] at e_654_7
  have hr := e_654_7
  linear_combination hr

theorem publicBatchWrapper86_f12731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 35) = a (.wire 79 43) * a (.virt 15696) := by
  have c40587 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40588 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40589 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_8
  simp only [← c40587, ← c40588, ← c40589] at e_654_8
  have hr := e_654_8
  linear_combination hr

theorem publicBatchWrapper86_f12732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 39) = a (.wire 79 43) * a (.virt 15697) := by
  have c40590 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40591 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40592 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_9
  simp only [← c40590, ← c40591, ← c40592] at e_654_9
  have hr := e_654_9
  linear_combination hr

theorem publicBatchWrapper86_f12733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 43) = a (.wire 79 43) * a (.virt 15698) := by
  have c40593 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40594 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40595 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_10
  simp only [← c40593, ← c40594, ← c40595] at e_654_10
  have hr := e_654_10
  linear_combination hr

theorem publicBatchWrapper86_f12734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 47) = a (.wire 79 43) * a (.virt 15699) := by
  have c40596 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40597 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40598 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_11
  simp only [← c40596, ← c40597, ← c40598] at e_654_11
  have hr := e_654_11
  linear_combination hr

theorem publicBatchWrapper86_f12735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 51) = a (.wire 79 43) * a (.virt 15701) := by
  have c40599 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40600 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40601 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_12
  simp only [← c40599, ← c40600, ← c40601] at e_654_12
  have hr := e_654_12
  linear_combination hr

theorem publicBatchWrapper86_f12736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 55) = a (.wire 79 43) * a (.virt 15702) := by
  have c40602 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40603 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40604 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_13
  simp only [← c40602, ← c40603, ← c40604] at e_654_13
  have hr := e_654_13
  linear_combination hr

theorem publicBatchWrapper86_f12737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 59) = a (.wire 79 43) * a (.virt 15703) := by
  have c40605 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40606 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40607 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_654_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_14
  simp only [← c40605, ← c40606, ← c40607] at e_654_14
  have hr := e_654_14
  linear_combination hr

theorem publicBatchWrapper86_f12738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 63) = a (.wire 79 43) * a (.virt 15704) := by
  have c40608 := (publicBatchWrapper86_copies1269 a h).1
  have c40609 := (publicBatchWrapper86_copies1269 a h).2.1
  have c40610 := (publicBatchWrapper86_copies1269 a h).2.2.1
  have e_654_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_15
  simp only [← c40608, ← c40609, ← c40610] at e_654_15
  have hr := e_654_15
  linear_combination hr

theorem publicBatchWrapper86_f12739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 67) = a (.wire 79 43) * a (.virt 15706) := by
  have c40611 := (publicBatchWrapper86_copies1269 a h).2.2.2.1
  have c40612 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.1
  have c40613 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.1
  have e_654_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_16
  simp only [← c40611, ← c40612, ← c40613] at e_654_16
  have hr := e_654_16
  linear_combination hr

theorem publicBatchWrapper86_f12740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 71) = a (.wire 79 43) * a (.virt 15707) := by
  have c40614 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.1
  have c40615 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.1
  have c40616 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.1
  have e_654_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_17
  simp only [← c40614, ← c40615, ← c40616] at e_654_17
  have hr := e_654_17
  linear_combination hr

theorem publicBatchWrapper86_f12741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 75) = a (.wire 79 43) * a (.virt 15708) := by
  have c40617 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.1
  have c40618 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40619 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_18
  simp only [← c40617, ← c40618, ← c40619] at e_654_18
  have hr := e_654_18
  linear_combination hr

theorem publicBatchWrapper86_f12742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 79) = a (.wire 79 43) * a (.virt 15709) := by
  have c40620 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40621 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40622 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_19
  simp only [← c40620, ← c40621, ← c40622] at e_654_19
  have hr := e_654_19
  linear_combination hr

theorem publicBatchWrapper86_f12743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 3) = a (.wire 79 43) * a (.virt 15711) := by
  have c40623 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40624 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40625 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_0
  simp only [← c40623, ← c40624, ← c40625] at e_655_0
  have hr := e_655_0
  linear_combination hr

theorem publicBatchWrapper86_f12744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 7) = a (.wire 79 43) * a (.virt 15712) := by
  have c40626 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40627 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40628 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_1
  simp only [← c40626, ← c40627, ← c40628] at e_655_1
  have hr := e_655_1
  linear_combination hr

theorem publicBatchWrapper86_f12745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 11) = a (.wire 79 43) * a (.virt 15713) := by
  have c40629 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40630 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40631 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_2
  simp only [← c40629, ← c40630, ← c40631] at e_655_2
  have hr := e_655_2
  linear_combination hr

theorem publicBatchWrapper86_f12746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 15) = a (.wire 79 43) * a (.virt 15714) := by
  have c40632 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40633 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40634 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_3
  simp only [← c40632, ← c40633, ← c40634] at e_655_3
  have hr := e_655_3
  linear_combination hr

theorem publicBatchWrapper86_f12747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 19) = a (.wire 79 43) * a (.virt 15716) := by
  have c40635 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40636 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40637 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_4
  simp only [← c40635, ← c40636, ← c40637] at e_655_4
  have hr := e_655_4
  linear_combination hr

theorem publicBatchWrapper86_f12748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 23) = a (.wire 79 43) * a (.virt 15717) := by
  have c40638 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40639 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40640 := (publicBatchWrapper86_copies1270 a h).1
  have e_655_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_5
  simp only [← c40638, ← c40639, ← c40640] at e_655_5
  have hr := e_655_5
  linear_combination hr

theorem publicBatchWrapper86_f12749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 27) = a (.wire 79 43) * a (.virt 15718) := by
  have c40641 := (publicBatchWrapper86_copies1270 a h).2.1
  have c40642 := (publicBatchWrapper86_copies1270 a h).2.2.1
  have c40643 := (publicBatchWrapper86_copies1270 a h).2.2.2.1
  have e_655_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_6
  simp only [← c40641, ← c40642, ← c40643] at e_655_6
  have hr := e_655_6
  linear_combination hr

theorem publicBatchWrapper86_f12750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 31) = a (.wire 79 43) * a (.virt 15719) := by
  have c40644 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.1
  have c40645 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.1
  have c40646 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.1
  have e_655_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_7
  simp only [← c40644, ← c40645, ← c40646] at e_655_7
  have hr := e_655_7
  linear_combination hr

theorem publicBatchWrapper86_f12751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 35) = a (.wire 79 43) * a (.virt 15721) := by
  have c40647 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.1
  have c40648 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.1
  have c40649 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.1
  have e_655_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_8
  simp only [← c40647, ← c40648, ← c40649] at e_655_8
  have hr := e_655_8
  linear_combination hr

theorem publicBatchWrapper86_f12752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 39) = a (.wire 79 43) * a (.virt 15722) := by
  have c40650 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40651 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40652 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_9
  simp only [← c40650, ← c40651, ← c40652] at e_655_9
  have hr := e_655_9
  linear_combination hr

theorem publicBatchWrapper86_f12753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 43) = a (.wire 79 43) * a (.virt 15723) := by
  have c40653 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40654 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40655 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_10
  simp only [← c40653, ← c40654, ← c40655] at e_655_10
  have hr := e_655_10
  linear_combination hr

theorem publicBatchWrapper86_f12754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 47) = a (.wire 79 43) * a (.virt 15724) := by
  have c40656 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40657 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40658 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_11
  simp only [← c40656, ← c40657, ← c40658] at e_655_11
  have hr := e_655_11
  linear_combination hr

theorem publicBatchWrapper86_f12755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 51) = a (.wire 79 43) * a (.virt 15726) := by
  have c40659 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40660 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40661 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_12
  simp only [← c40659, ← c40660, ← c40661] at e_655_12
  have hr := e_655_12
  linear_combination hr

theorem publicBatchWrapper86_f12756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 55) = a (.wire 79 43) * a (.virt 15727) := by
  have c40662 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40663 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40664 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_13
  simp only [← c40662, ← c40663, ← c40664] at e_655_13
  have hr := e_655_13
  linear_combination hr

theorem publicBatchWrapper86_f12757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 59) = a (.wire 79 43) * a (.virt 15728) := by
  have c40665 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40666 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40667 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_14
  simp only [← c40665, ← c40666, ← c40667] at e_655_14
  have hr := e_655_14
  linear_combination hr

theorem publicBatchWrapper86_f12758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 63) = a (.wire 79 43) * a (.virt 15729) := by
  have c40668 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40669 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40670 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_15
  simp only [← c40668, ← c40669, ← c40670] at e_655_15
  have hr := e_655_15
  linear_combination hr

theorem publicBatchWrapper86_f12759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 67) = a (.wire 79 43) * a (.virt 15731) := by
  have c40671 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40672 := (publicBatchWrapper86_copies1271 a h).1
  have c40673 := (publicBatchWrapper86_copies1271 a h).2.1
  have e_655_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_16
  simp only [← c40671, ← c40672, ← c40673] at e_655_16
  have hr := e_655_16
  linear_combination hr

theorem publicBatchWrapper86_f12760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 71) = a (.wire 79 43) * a (.virt 15732) := by
  have c40674 := (publicBatchWrapper86_copies1271 a h).2.2.1
  have c40675 := (publicBatchWrapper86_copies1271 a h).2.2.2.1
  have c40676 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.1
  have e_655_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_17
  simp only [← c40674, ← c40675, ← c40676] at e_655_17
  have hr := e_655_17
  linear_combination hr

theorem publicBatchWrapper86_f12761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 75) = a (.wire 79 43) * a (.virt 15733) := by
  have c40677 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.1
  have c40678 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.1
  have c40679 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.1
  have e_655_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_18
  simp only [← c40677, ← c40678, ← c40679] at e_655_18
  have hr := e_655_18
  linear_combination hr

theorem publicBatchWrapper86_f12762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 79) = a (.wire 79 43) * a (.virt 15734) := by
  have c40680 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.1
  have c40681 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.1
  have c40682 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_655_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_19
  simp only [← c40680, ← c40681, ← c40682] at e_655_19
  have hr := e_655_19
  linear_combination hr

theorem publicBatchWrapper86_f12763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 3) = a (.wire 79 43) * a (.virt 15736) := by
  have c40683 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40684 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40685 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_0
  simp only [← c40683, ← c40684, ← c40685] at e_656_0
  have hr := e_656_0
  linear_combination hr

theorem publicBatchWrapper86_f12764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 7) = a (.wire 79 43) * a (.virt 15737) := by
  have c40686 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40687 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40688 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_1
  simp only [← c40686, ← c40687, ← c40688] at e_656_1
  have hr := e_656_1
  linear_combination hr

theorem publicBatchWrapper86_f12765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 11) = a (.wire 79 43) * a (.virt 15738) := by
  have c40689 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40690 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40691 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_2
  simp only [← c40689, ← c40690, ← c40691] at e_656_2
  have hr := e_656_2
  linear_combination hr

theorem publicBatchWrapper86_f12766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 15) = a (.wire 79 43) * a (.virt 15739) := by
  have c40692 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40693 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40694 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_3
  simp only [← c40692, ← c40693, ← c40694] at e_656_3
  have hr := e_656_3
  linear_combination hr

theorem publicBatchWrapper86_f12767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 19) = a (.wire 79 43) * a (.virt 15741) := by
  have c40695 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40696 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40697 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_4
  simp only [← c40695, ← c40696, ← c40697] at e_656_4
  have hr := e_656_4
  linear_combination hr

theorem publicBatchWrapper86_f12768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 23) = a (.wire 79 43) * a (.virt 15742) := by
  have c40698 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40699 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40700 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_5
  simp only [← c40698, ← c40699, ← c40700] at e_656_5
  have hr := e_656_5
  linear_combination hr

theorem publicBatchWrapper86_f12769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 27) = a (.wire 79 43) * a (.virt 15743) := by
  have c40701 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40702 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40703 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_656_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_6
  simp only [← c40701, ← c40702, ← c40703] at e_656_6
  have hr := e_656_6
  linear_combination hr

theorem publicBatchWrapper86_f12770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 31) = a (.wire 79 43) * a (.virt 15744) := by
  have c40704 := (publicBatchWrapper86_copies1272 a h).1
  have c40705 := (publicBatchWrapper86_copies1272 a h).2.1
  have c40706 := (publicBatchWrapper86_copies1272 a h).2.2.1
  have e_656_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_7
  simp only [← c40704, ← c40705, ← c40706] at e_656_7
  have hr := e_656_7
  linear_combination hr

theorem publicBatchWrapper86_f12771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 35) = a (.wire 79 43) * a (.virt 15746) := by
  have c40707 := (publicBatchWrapper86_copies1272 a h).2.2.2.1
  have c40708 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.1
  have c40709 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.1
  have e_656_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_8
  simp only [← c40707, ← c40708, ← c40709] at e_656_8
  have hr := e_656_8
  linear_combination hr

theorem publicBatchWrapper86_f12772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 39) = a (.wire 79 43) * a (.virt 15747) := by
  have c40710 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.1
  have c40711 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.1
  have c40712 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.1
  have e_656_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_9
  simp only [← c40710, ← c40711, ← c40712] at e_656_9
  have hr := e_656_9
  linear_combination hr

theorem publicBatchWrapper86_f12773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 43) = a (.wire 79 43) * a (.virt 15748) := by
  have c40713 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.1
  have c40714 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40715 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_10
  simp only [← c40713, ← c40714, ← c40715] at e_656_10
  have hr := e_656_10
  linear_combination hr

theorem publicBatchWrapper86_f12774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 47) = a (.wire 79 43) * a (.virt 15749) := by
  have c40716 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40717 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40718 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_11
  simp only [← c40716, ← c40717, ← c40718] at e_656_11
  have hr := e_656_11
  linear_combination hr

theorem publicBatchWrapper86_f12775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 51) = a (.wire 79 43) * a (.virt 15751) := by
  have c40719 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40720 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40721 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_12
  simp only [← c40719, ← c40720, ← c40721] at e_656_12
  have hr := e_656_12
  linear_combination hr

theorem publicBatchWrapper86_f12776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 55) = a (.wire 79 43) * a (.virt 15752) := by
  have c40722 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40723 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40724 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_13
  simp only [← c40722, ← c40723, ← c40724] at e_656_13
  have hr := e_656_13
  linear_combination hr

theorem publicBatchWrapper86_f12777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 59) = a (.wire 79 43) * a (.virt 15753) := by
  have c40725 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40726 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40727 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_14
  simp only [← c40725, ← c40726, ← c40727] at e_656_14
  have hr := e_656_14
  linear_combination hr

theorem publicBatchWrapper86_f12778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 63) = a (.wire 79 43) * a (.virt 15754) := by
  have c40728 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40729 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40730 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_15
  simp only [← c40728, ← c40729, ← c40730] at e_656_15
  have hr := e_656_15
  linear_combination hr

theorem publicBatchWrapper86_f12779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 67) = a (.wire 79 43) * a (.virt 15756) := by
  have c40731 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40732 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40733 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_16
  simp only [← c40731, ← c40732, ← c40733] at e_656_16
  have hr := e_656_16
  linear_combination hr

theorem publicBatchWrapper86_f12780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 71) = a (.wire 79 43) * a (.virt 15757) := by
  have c40734 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40735 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40736 := (publicBatchWrapper86_copies1273 a h).1
  have e_656_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_17
  simp only [← c40734, ← c40735, ← c40736] at e_656_17
  have hr := e_656_17
  linear_combination hr

theorem publicBatchWrapper86_f12781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 75) = a (.wire 79 43) * a (.virt 15758) := by
  have c40737 := (publicBatchWrapper86_copies1273 a h).2.1
  have c40738 := (publicBatchWrapper86_copies1273 a h).2.2.1
  have c40739 := (publicBatchWrapper86_copies1273 a h).2.2.2.1
  have e_656_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_18
  simp only [← c40737, ← c40738, ← c40739] at e_656_18
  have hr := e_656_18
  linear_combination hr

theorem publicBatchWrapper86_f12782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 79) = a (.wire 79 43) * a (.virt 15759) := by
  have c40740 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.1
  have c40741 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.1
  have c40742 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.1
  have e_656_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_19
  simp only [← c40740, ← c40741, ← c40742] at e_656_19
  have hr := e_656_19
  linear_combination hr

theorem publicBatchWrapper86_f12783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 3) = a (.wire 79 43) * a (.virt 15761) := by
  have c40743 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.1
  have c40744 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.1
  have c40745 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.1
  have e_657_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_0
  simp only [← c40743, ← c40744, ← c40745] at e_657_0
  have hr := e_657_0
  linear_combination hr

theorem publicBatchWrapper86_f12784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 7) = a (.wire 79 43) * a (.virt 15762) := by
  have c40746 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40747 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40748 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_1
  simp only [← c40746, ← c40747, ← c40748] at e_657_1
  have hr := e_657_1
  linear_combination hr

theorem publicBatchWrapper86_f12785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 11) = a (.wire 79 43) * a (.virt 15763) := by
  have c40749 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40750 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40751 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_2
  simp only [← c40749, ← c40750, ← c40751] at e_657_2
  have hr := e_657_2
  linear_combination hr

theorem publicBatchWrapper86_f12786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 15) = a (.wire 79 43) * a (.virt 15764) := by
  have c40752 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40753 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40754 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_3
  simp only [← c40752, ← c40753, ← c40754] at e_657_3
  have hr := e_657_3
  linear_combination hr

theorem publicBatchWrapper86_f12787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 19) = a (.wire 79 43) * a (.virt 15766) := by
  have c40755 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40756 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40757 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_4
  simp only [← c40755, ← c40756, ← c40757] at e_657_4
  have hr := e_657_4
  linear_combination hr

theorem publicBatchWrapper86_f12788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 23) = a (.wire 79 43) * a (.virt 15767) := by
  have c40758 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40759 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40760 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_5
  simp only [← c40758, ← c40759, ← c40760] at e_657_5
  have hr := e_657_5
  linear_combination hr

theorem publicBatchWrapper86_f12789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 27) = a (.wire 79 43) * a (.virt 15768) := by
  have c40761 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40762 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40763 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_6
  simp only [← c40761, ← c40762, ← c40763] at e_657_6
  have hr := e_657_6
  linear_combination hr

theorem publicBatchWrapper86_f12790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 31) = a (.wire 79 43) * a (.virt 15769) := by
  have c40764 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40765 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40766 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_7
  simp only [← c40764, ← c40765, ← c40766] at e_657_7
  have hr := e_657_7
  linear_combination hr

theorem publicBatchWrapper86_f12791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 35) = a (.wire 79 79) * a (.virt 15811) := by
  have c40767 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40768 := (publicBatchWrapper86_copies1274 a h).1
  have c40769 := (publicBatchWrapper86_copies1274 a h).2.1
  have e_657_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_8
  simp only [← c40767, ← c40768, ← c40769] at e_657_8
  have hr := e_657_8
  linear_combination hr

theorem publicBatchWrapper86_f12792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 39) = a (.wire 79 79) * a (.virt 15812) := by
  have c40770 := (publicBatchWrapper86_copies1274 a h).2.2.1
  have c40771 := (publicBatchWrapper86_copies1274 a h).2.2.2.1
  have c40772 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.1
  have e_657_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_9
  simp only [← c40770, ← c40771, ← c40772] at e_657_9
  have hr := e_657_9
  linear_combination hr

theorem publicBatchWrapper86_f12793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 43) = a (.wire 79 79) * a (.virt 15813) := by
  have c40773 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.1
  have c40774 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.1
  have c40775 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.1
  have e_657_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_10
  simp only [← c40773, ← c40774, ← c40775] at e_657_10
  have hr := e_657_10
  linear_combination hr

theorem publicBatchWrapper86_f12794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 47) = a (.wire 79 79) * a (.virt 15814) := by
  have c40776 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.1
  have c40777 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.1
  have c40778 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_657_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_11
  simp only [← c40776, ← c40777, ← c40778] at e_657_11
  have hr := e_657_11
  linear_combination hr

theorem publicBatchWrapper86_f12795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 51) = a (.wire 79 79) * a (.virt 15816) := by
  have c40779 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40780 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40781 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_12
  simp only [← c40779, ← c40780, ← c40781] at e_657_12
  have hr := e_657_12
  linear_combination hr

theorem publicBatchWrapper86_f12796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 55) = a (.wire 79 79) * a (.virt 15817) := by
  have c40782 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40783 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40784 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_13
  simp only [← c40782, ← c40783, ← c40784] at e_657_13
  have hr := e_657_13
  linear_combination hr

theorem publicBatchWrapper86_f12797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 59) = a (.wire 79 79) * a (.virt 15818) := by
  have c40785 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40786 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40787 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_14
  simp only [← c40785, ← c40786, ← c40787] at e_657_14
  have hr := e_657_14
  linear_combination hr

theorem publicBatchWrapper86_f12798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 63) = a (.wire 79 79) * a (.virt 15819) := by
  have c40788 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40789 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40790 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_15
  simp only [← c40788, ← c40789, ← c40790] at e_657_15
  have hr := e_657_15
  linear_combination hr

theorem publicBatchWrapper86_f12799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 67) = a (.wire 79 79) * a (.virt 15821) := by
  have c40791 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40792 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40793 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_16
  simp only [← c40791, ← c40792, ← c40793] at e_657_16
  have hr := e_657_16
  linear_combination hr

theorem publicBatchWrapper86_f12800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 71) = a (.wire 79 79) * a (.virt 15822) := by
  have c40794 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40795 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40796 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_17
  simp only [← c40794, ← c40795, ← c40796] at e_657_17
  have hr := e_657_17
  linear_combination hr

theorem publicBatchWrapper86_f12801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 75) = a (.wire 79 79) * a (.virt 15823) := by
  have c40797 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40798 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40799 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_657_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_18
  simp only [← c40797, ← c40798, ← c40799] at e_657_18
  have hr := e_657_18
  linear_combination hr

theorem publicBatchWrapper86_f12802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 79) = a (.wire 79 79) * a (.virt 15824) := by
  have c40800 := (publicBatchWrapper86_copies1275 a h).1
  have c40801 := (publicBatchWrapper86_copies1275 a h).2.1
  have c40802 := (publicBatchWrapper86_copies1275 a h).2.2.1
  have e_657_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_19
  simp only [← c40800, ← c40801, ← c40802] at e_657_19
  have hr := e_657_19
  linear_combination hr

theorem publicBatchWrapper86_f12803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 3) = a (.wire 79 79) * a (.virt 15826) := by
  have c40803 := (publicBatchWrapper86_copies1275 a h).2.2.2.1
  have c40804 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.1
  have c40805 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.1
  have e_658_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_0
  simp only [← c40803, ← c40804, ← c40805] at e_658_0
  have hr := e_658_0
  linear_combination hr

theorem publicBatchWrapper86_f12804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 7) = a (.wire 79 79) * a (.virt 15827) := by
  have c40806 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.1
  have c40807 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.1
  have c40808 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.1
  have e_658_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_1
  simp only [← c40806, ← c40807, ← c40808] at e_658_1
  have hr := e_658_1
  linear_combination hr

theorem publicBatchWrapper86_f12805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 11) = a (.wire 79 79) * a (.virt 15828) := by
  have c40809 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.1
  have c40810 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40811 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_2
  simp only [← c40809, ← c40810, ← c40811] at e_658_2
  have hr := e_658_2
  linear_combination hr

theorem publicBatchWrapper86_f12806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 15) = a (.wire 79 79) * a (.virt 15829) := by
  have c40812 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40813 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40814 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_3
  simp only [← c40812, ← c40813, ← c40814] at e_658_3
  have hr := e_658_3
  linear_combination hr

theorem publicBatchWrapper86_f12807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 19) = a (.wire 79 79) * a (.virt 15831) := by
  have c40815 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40816 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40817 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_4
  simp only [← c40815, ← c40816, ← c40817] at e_658_4
  have hr := e_658_4
  linear_combination hr

theorem publicBatchWrapper86_f12808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 23) = a (.wire 79 79) * a (.virt 15832) := by
  have c40818 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40819 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40820 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_5
  simp only [← c40818, ← c40819, ← c40820] at e_658_5
  have hr := e_658_5
  linear_combination hr

theorem publicBatchWrapper86_f12809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 27) = a (.wire 79 79) * a (.virt 15833) := by
  have c40821 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40822 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40823 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_6
  simp only [← c40821, ← c40822, ← c40823] at e_658_6
  have hr := e_658_6
  linear_combination hr

theorem publicBatchWrapper86_f12810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 31) = a (.wire 79 79) * a (.virt 15834) := by
  have c40824 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40825 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40826 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_7
  simp only [← c40824, ← c40825, ← c40826] at e_658_7
  have hr := e_658_7
  linear_combination hr

theorem publicBatchWrapper86_f12811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 35) = a (.wire 79 79) * a (.virt 15836) := by
  have c40827 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40828 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40829 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_8
  simp only [← c40827, ← c40828, ← c40829] at e_658_8
  have hr := e_658_8
  linear_combination hr

theorem publicBatchWrapper86_f12812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 39) = a (.wire 79 79) * a (.virt 15837) := by
  have c40830 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40831 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40832 := (publicBatchWrapper86_copies1276 a h).1
  have e_658_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_9
  simp only [← c40830, ← c40831, ← c40832] at e_658_9
  have hr := e_658_9
  linear_combination hr

theorem publicBatchWrapper86_f12813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 43) = a (.wire 79 79) * a (.virt 15838) := by
  have c40833 := (publicBatchWrapper86_copies1276 a h).2.1
  have c40834 := (publicBatchWrapper86_copies1276 a h).2.2.1
  have c40835 := (publicBatchWrapper86_copies1276 a h).2.2.2.1
  have e_658_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_10
  simp only [← c40833, ← c40834, ← c40835] at e_658_10
  have hr := e_658_10
  linear_combination hr

theorem publicBatchWrapper86_f12814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 47) = a (.wire 79 79) * a (.virt 15839) := by
  have c40836 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.1
  have c40837 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.1
  have c40838 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.1
  have e_658_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_11
  simp only [← c40836, ← c40837, ← c40838] at e_658_11
  have hr := e_658_11
  linear_combination hr

theorem publicBatchWrapper86_f12815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 51) = a (.wire 79 79) * a (.virt 15841) := by
  have c40839 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.1
  have c40840 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.1
  have c40841 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.1
  have e_658_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_12
  simp only [← c40839, ← c40840, ← c40841] at e_658_12
  have hr := e_658_12
  linear_combination hr

theorem publicBatchWrapper86_f12816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 55) = a (.wire 79 79) * a (.virt 15842) := by
  have c40842 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40843 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40844 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_13
  simp only [← c40842, ← c40843, ← c40844] at e_658_13
  have hr := e_658_13
  linear_combination hr

theorem publicBatchWrapper86_f12817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 59) = a (.wire 79 79) * a (.virt 15843) := by
  have c40845 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40846 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40847 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_14
  simp only [← c40845, ← c40846, ← c40847] at e_658_14
  have hr := e_658_14
  linear_combination hr

theorem publicBatchWrapper86_f12818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 63) = a (.wire 79 79) * a (.virt 15844) := by
  have c40848 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40849 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40850 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_15
  simp only [← c40848, ← c40849, ← c40850] at e_658_15
  have hr := e_658_15
  linear_combination hr

theorem publicBatchWrapper86_f12819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 67) = a (.wire 79 79) * a (.virt 15846) := by
  have c40851 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40852 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40853 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_16
  simp only [← c40851, ← c40852, ← c40853] at e_658_16
  have hr := e_658_16
  linear_combination hr

theorem publicBatchWrapper86_f12820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 71) = a (.wire 79 79) * a (.virt 15847) := by
  have c40854 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40855 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40856 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_17
  simp only [← c40854, ← c40855, ← c40856] at e_658_17
  have hr := e_658_17
  linear_combination hr

theorem publicBatchWrapper86_f12821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 75) = a (.wire 79 79) * a (.virt 15848) := by
  have c40857 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40858 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40859 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_18
  simp only [← c40857, ← c40858, ← c40859] at e_658_18
  have hr := e_658_18
  linear_combination hr

theorem publicBatchWrapper86_f12822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 79) = a (.wire 79 79) * a (.virt 15849) := by
  have c40860 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40861 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40862 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_19
  simp only [← c40860, ← c40861, ← c40862] at e_658_19
  have hr := e_658_19
  linear_combination hr

theorem publicBatchWrapper86_f12823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 3) = a (.wire 79 79) * a (.virt 15851) := by
  have c40863 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40864 := (publicBatchWrapper86_copies1277 a h).1
  have c40865 := (publicBatchWrapper86_copies1277 a h).2.1
  have e_659_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_0
  simp only [← c40863, ← c40864, ← c40865] at e_659_0
  have hr := e_659_0
  linear_combination hr

theorem publicBatchWrapper86_f12824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 7) = a (.wire 79 79) * a (.virt 15852) := by
  have c40866 := (publicBatchWrapper86_copies1277 a h).2.2.1
  have c40867 := (publicBatchWrapper86_copies1277 a h).2.2.2.1
  have c40868 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.1
  have e_659_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_1
  simp only [← c40866, ← c40867, ← c40868] at e_659_1
  have hr := e_659_1
  linear_combination hr

theorem publicBatchWrapper86_f12825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 11) = a (.wire 79 79) * a (.virt 15853) := by
  have c40869 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.1
  have c40870 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.1
  have c40871 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.1
  have e_659_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_2
  simp only [← c40869, ← c40870, ← c40871] at e_659_2
  have hr := e_659_2
  linear_combination hr

theorem publicBatchWrapper86_f12826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 15) = a (.wire 79 79) * a (.virt 15854) := by
  have c40872 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.1
  have c40873 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.1
  have c40874 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_659_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_3
  simp only [← c40872, ← c40873, ← c40874] at e_659_3
  have hr := e_659_3
  linear_combination hr

theorem publicBatchWrapper86_f12827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 19) = a (.wire 79 79) * a (.virt 15856) := by
  have c40875 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40876 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40877 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_4
  simp only [← c40875, ← c40876, ← c40877] at e_659_4
  have hr := e_659_4
  linear_combination hr

theorem publicBatchWrapper86_f12828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 23) = a (.wire 79 79) * a (.virt 15857) := by
  have c40878 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40879 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40880 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_5
  simp only [← c40878, ← c40879, ← c40880] at e_659_5
  have hr := e_659_5
  linear_combination hr

theorem publicBatchWrapper86_f12829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 27) = a (.wire 79 79) * a (.virt 15858) := by
  have c40881 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40882 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40883 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_6
  simp only [← c40881, ← c40882, ← c40883] at e_659_6
  have hr := e_659_6
  linear_combination hr

theorem publicBatchWrapper86_f12830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 31) = a (.wire 79 79) * a (.virt 15859) := by
  have c40884 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40885 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40886 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_7
  simp only [← c40884, ← c40885, ← c40886] at e_659_7
  have hr := e_659_7
  linear_combination hr

theorem publicBatchWrapper86_f12831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 35) = a (.wire 79 79) * a (.virt 15861) := by
  have c40887 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40888 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40889 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_8
  simp only [← c40887, ← c40888, ← c40889] at e_659_8
  have hr := e_659_8
  linear_combination hr

theorem publicBatchWrapper86_f12832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 39) = a (.wire 79 79) * a (.virt 15862) := by
  have c40890 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40891 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40892 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_9
  simp only [← c40890, ← c40891, ← c40892] at e_659_9
  have hr := e_659_9
  linear_combination hr

theorem publicBatchWrapper86_f12833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 43) = a (.wire 79 79) * a (.virt 15863) := by
  have c40893 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40894 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40895 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_659_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_10
  simp only [← c40893, ← c40894, ← c40895] at e_659_10
  have hr := e_659_10
  linear_combination hr

theorem publicBatchWrapper86_f12834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 47) = a (.wire 79 79) * a (.virt 15864) := by
  have c40896 := (publicBatchWrapper86_copies1278 a h).1
  have c40897 := (publicBatchWrapper86_copies1278 a h).2.1
  have c40898 := (publicBatchWrapper86_copies1278 a h).2.2.1
  have e_659_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_11
  simp only [← c40896, ← c40897, ← c40898] at e_659_11
  have hr := e_659_11
  linear_combination hr

theorem publicBatchWrapper86_f12835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 51) = a (.wire 79 79) * a (.virt 15866) := by
  have c40899 := (publicBatchWrapper86_copies1278 a h).2.2.2.1
  have c40900 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.1
  have c40901 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.1
  have e_659_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_12
  simp only [← c40899, ← c40900, ← c40901] at e_659_12
  have hr := e_659_12
  linear_combination hr

theorem publicBatchWrapper86_f12836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 55) = a (.wire 79 79) * a (.virt 15867) := by
  have c40902 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.1
  have c40903 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.1
  have c40904 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.1
  have e_659_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_13
  simp only [← c40902, ← c40903, ← c40904] at e_659_13
  have hr := e_659_13
  linear_combination hr

theorem publicBatchWrapper86_f12837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 59) = a (.wire 79 79) * a (.virt 15868) := by
  have c40905 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.1
  have c40906 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40907 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_14
  simp only [← c40905, ← c40906, ← c40907] at e_659_14
  have hr := e_659_14
  linear_combination hr

theorem publicBatchWrapper86_f12838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 63) = a (.wire 79 79) * a (.virt 15869) := by
  have c40908 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40909 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40910 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_15
  simp only [← c40908, ← c40909, ← c40910] at e_659_15
  have hr := e_659_15
  linear_combination hr

theorem publicBatchWrapper86_f12839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 67) = a (.wire 79 79) * a (.virt 15871) := by
  have c40911 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40912 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40913 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_16
  simp only [← c40911, ← c40912, ← c40913] at e_659_16
  have hr := e_659_16
  linear_combination hr

theorem publicBatchWrapper86_f12840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 71) = a (.wire 79 79) * a (.virt 15872) := by
  have c40914 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40915 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40916 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_17
  simp only [← c40914, ← c40915, ← c40916] at e_659_17
  have hr := e_659_17
  linear_combination hr

theorem publicBatchWrapper86_f12841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 75) = a (.wire 79 79) * a (.virt 15873) := by
  have c40917 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40918 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40919 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_18
  simp only [← c40917, ← c40918, ← c40919] at e_659_18
  have hr := e_659_18
  linear_combination hr

theorem publicBatchWrapper86_f12842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 79) = a (.wire 79 79) * a (.virt 15874) := by
  have c40920 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40921 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40922 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_19
  simp only [← c40920, ← c40921, ← c40922] at e_659_19
  have hr := e_659_19
  linear_combination hr

theorem publicBatchWrapper86_f12843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 3) = a (.wire 79 79) * a (.virt 15876) := by
  have c40923 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40924 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40925 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_0
  simp only [← c40923, ← c40924, ← c40925] at e_660_0
  have hr := e_660_0
  linear_combination hr

theorem publicBatchWrapper86_f12844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 7) = a (.wire 79 79) * a (.virt 15877) := by
  have c40926 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40927 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40928 := (publicBatchWrapper86_copies1279 a h).1
  have e_660_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_1
  simp only [← c40926, ← c40927, ← c40928] at e_660_1
  have hr := e_660_1
  linear_combination hr

theorem publicBatchWrapper86_f12845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 11) = a (.wire 79 79) * a (.virt 15878) := by
  have c40929 := (publicBatchWrapper86_copies1279 a h).2.1
  have c40930 := (publicBatchWrapper86_copies1279 a h).2.2.1
  have c40931 := (publicBatchWrapper86_copies1279 a h).2.2.2.1
  have e_660_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_2
  simp only [← c40929, ← c40930, ← c40931] at e_660_2
  have hr := e_660_2
  linear_combination hr

theorem publicBatchWrapper86_f12846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 15) = a (.wire 79 79) * a (.virt 15879) := by
  have c40932 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.1
  have c40933 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.1
  have c40934 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.1
  have e_660_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_3
  simp only [← c40932, ← c40933, ← c40934] at e_660_3
  have hr := e_660_3
  linear_combination hr

theorem publicBatchWrapper86_f12847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 19) = a (.wire 79 79) * a (.virt 15881) := by
  have c40935 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.1
  have c40936 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.1
  have c40937 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.1
  have e_660_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_4
  simp only [← c40935, ← c40936, ← c40937] at e_660_4
  have hr := e_660_4
  linear_combination hr

theorem publicBatchWrapper86_f12848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 23) = a (.wire 79 79) * a (.virt 15882) := by
  have c40938 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40939 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40940 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_5
  simp only [← c40938, ← c40939, ← c40940] at e_660_5
  have hr := e_660_5
  linear_combination hr

theorem publicBatchWrapper86_f12849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 27) = a (.wire 79 79) * a (.virt 15883) := by
  have c40941 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40942 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40943 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_6
  simp only [← c40941, ← c40942, ← c40943] at e_660_6
  have hr := e_660_6
  linear_combination hr

theorem publicBatchWrapper86_f12850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 31) = a (.wire 79 79) * a (.virt 15884) := by
  have c40944 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40945 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40946 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_7
  simp only [← c40944, ← c40945, ← c40946] at e_660_7
  have hr := e_660_7
  linear_combination hr

theorem publicBatchWrapper86_f12851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 35) = a (.wire 79 79) * a (.virt 15886) := by
  have c40947 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40948 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40949 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_8
  simp only [← c40947, ← c40948, ← c40949] at e_660_8
  have hr := e_660_8
  linear_combination hr

theorem publicBatchWrapper86_f12852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 39) = a (.wire 79 79) * a (.virt 15887) := by
  have c40950 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40951 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40952 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_9
  simp only [← c40950, ← c40951, ← c40952] at e_660_9
  have hr := e_660_9
  linear_combination hr

theorem publicBatchWrapper86_f12853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 43) = a (.wire 79 79) * a (.virt 15888) := by
  have c40953 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40954 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40955 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_10
  simp only [← c40953, ← c40954, ← c40955] at e_660_10
  have hr := e_660_10
  linear_combination hr

theorem publicBatchWrapper86_f12854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 47) = a (.wire 79 79) * a (.virt 15889) := by
  have c40956 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40957 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40958 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_11
  simp only [← c40956, ← c40957, ← c40958] at e_660_11
  have hr := e_660_11
  linear_combination hr

theorem publicBatchWrapper86_f12855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 51) = a (.wire 79 79) * a (.virt 15891) := by
  have c40959 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40960 := (publicBatchWrapper86_copies1280 a h).1
  have c40961 := (publicBatchWrapper86_copies1280 a h).2.1
  have e_660_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_12
  simp only [← c40959, ← c40960, ← c40961] at e_660_12
  have hr := e_660_12
  linear_combination hr

theorem publicBatchWrapper86_f12856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 55) = a (.wire 79 79) * a (.virt 15892) := by
  have c40962 := (publicBatchWrapper86_copies1280 a h).2.2.1
  have c40963 := (publicBatchWrapper86_copies1280 a h).2.2.2.1
  have c40964 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.1
  have e_660_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_13
  simp only [← c40962, ← c40963, ← c40964] at e_660_13
  have hr := e_660_13
  linear_combination hr

theorem publicBatchWrapper86_f12857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 59) = a (.wire 79 79) * a (.virt 15893) := by
  have c40965 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.1
  have c40966 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.1
  have c40967 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.1
  have e_660_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_14
  simp only [← c40965, ← c40966, ← c40967] at e_660_14
  have hr := e_660_14
  linear_combination hr

theorem publicBatchWrapper86_f12858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 63) = a (.wire 79 79) * a (.virt 15894) := by
  have c40968 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.1
  have c40969 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.1
  have c40970 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_660_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_15
  simp only [← c40968, ← c40969, ← c40970] at e_660_15
  have hr := e_660_15
  linear_combination hr

theorem publicBatchWrapper86_f12859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 67) = a (.wire 79 79) * a (.virt 15896) := by
  have c40971 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40972 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40973 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_16
  simp only [← c40971, ← c40972, ← c40973] at e_660_16
  have hr := e_660_16
  linear_combination hr

theorem publicBatchWrapper86_f12860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 71) = a (.wire 79 79) * a (.virt 15897) := by
  have c40974 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40975 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40976 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_17
  simp only [← c40974, ← c40975, ← c40976] at e_660_17
  have hr := e_660_17
  linear_combination hr

theorem publicBatchWrapper86_f12861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 75) = a (.wire 79 79) * a (.virt 15898) := by
  have c40977 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40978 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40979 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_18
  simp only [← c40977, ← c40978, ← c40979] at e_660_18
  have hr := e_660_18
  linear_combination hr

theorem publicBatchWrapper86_f12862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 79) = a (.wire 79 79) * a (.virt 15899) := by
  have c40980 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40981 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40982 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_19
  simp only [← c40980, ← c40981, ← c40982] at e_660_19
  have hr := e_660_19
  linear_combination hr

theorem publicBatchWrapper86_f12863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 3) = a (.wire 79 79) * a (.virt 15901) := by
  have c40983 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40984 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40985 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_0
  simp only [← c40983, ← c40984, ← c40985] at e_661_0
  have hr := e_661_0
  linear_combination hr

theorem publicBatchWrapper86_f12864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 7) = a (.wire 79 79) * a (.virt 15902) := by
  have c40986 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40987 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40988 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_1
  simp only [← c40986, ← c40987, ← c40988] at e_661_1
  have hr := e_661_1
  linear_combination hr

theorem publicBatchWrapper86_f12865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 11) = a (.wire 79 79) * a (.virt 15903) := by
  have c40989 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40990 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40991 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_661_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_2
  simp only [← c40989, ← c40990, ← c40991] at e_661_2
  have hr := e_661_2
  linear_combination hr

theorem publicBatchWrapper86_f12866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 15) = a (.wire 79 79) * a (.virt 15904) := by
  have c40992 := (publicBatchWrapper86_copies1281 a h).1
  have c40993 := (publicBatchWrapper86_copies1281 a h).2.1
  have c40994 := (publicBatchWrapper86_copies1281 a h).2.2.1
  have e_661_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_3
  simp only [← c40992, ← c40993, ← c40994] at e_661_3
  have hr := e_661_3
  linear_combination hr

theorem publicBatchWrapper86_f12867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 19) = a (.wire 79 79) * a (.virt 15906) := by
  have c40995 := (publicBatchWrapper86_copies1281 a h).2.2.2.1
  have c40996 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.1
  have c40997 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.1
  have e_661_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_4
  simp only [← c40995, ← c40996, ← c40997] at e_661_4
  have hr := e_661_4
  linear_combination hr

theorem publicBatchWrapper86_f12868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 23) = a (.wire 79 79) * a (.virt 15907) := by
  have c40998 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.1
  have c40999 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.1
  have c41000 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.1
  have e_661_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_5
  simp only [← c40998, ← c40999, ← c41000] at e_661_5
  have hr := e_661_5
  linear_combination hr

theorem publicBatchWrapper86_f12869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 27) = a (.wire 79 79) * a (.virt 15908) := by
  have c41001 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.1
  have c41002 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41003 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_6
  simp only [← c41001, ← c41002, ← c41003] at e_661_6
  have hr := e_661_6
  linear_combination hr

theorem publicBatchWrapper86_f12870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 31) = a (.wire 79 79) * a (.virt 15909) := by
  have c41004 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41005 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41006 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_7
  simp only [← c41004, ← c41005, ← c41006] at e_661_7
  have hr := e_661_7
  linear_combination hr

theorem publicBatchWrapper86_f12871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 35) = a (.wire 79 79) * a (.virt 15911) := by
  have c41007 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41008 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41009 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_8
  simp only [← c41007, ← c41008, ← c41009] at e_661_8
  have hr := e_661_8
  linear_combination hr

theorem publicBatchWrapper86_f12872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 39) = a (.wire 79 79) * a (.virt 15912) := by
  have c41010 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41011 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41012 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_9
  simp only [← c41010, ← c41011, ← c41012] at e_661_9
  have hr := e_661_9
  linear_combination hr

theorem publicBatchWrapper86_f12873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 43) = a (.wire 79 79) * a (.virt 15913) := by
  have c41013 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41014 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41015 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_10
  simp only [← c41013, ← c41014, ← c41015] at e_661_10
  have hr := e_661_10
  linear_combination hr

theorem publicBatchWrapper86_f12874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 47) = a (.wire 79 79) * a (.virt 15914) := by
  have c41016 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41017 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41018 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_11
  simp only [← c41016, ← c41017, ← c41018] at e_661_11
  have hr := e_661_11
  linear_combination hr

theorem publicBatchWrapper86_f12875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 51) = a (.wire 79 79) * a (.virt 15916) := by
  have c41019 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41020 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41021 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_12
  simp only [← c41019, ← c41020, ← c41021] at e_661_12
  have hr := e_661_12
  linear_combination hr

theorem publicBatchWrapper86_f12876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 55) = a (.wire 79 79) * a (.virt 15917) := by
  have c41022 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41023 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41024 := (publicBatchWrapper86_copies1282 a h).1
  have e_661_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_13
  simp only [← c41022, ← c41023, ← c41024] at e_661_13
  have hr := e_661_13
  linear_combination hr

theorem publicBatchWrapper86_f12877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 59) = a (.wire 79 79) * a (.virt 15918) := by
  have c41025 := (publicBatchWrapper86_copies1282 a h).2.1
  have c41026 := (publicBatchWrapper86_copies1282 a h).2.2.1
  have c41027 := (publicBatchWrapper86_copies1282 a h).2.2.2.1
  have e_661_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_14
  simp only [← c41025, ← c41026, ← c41027] at e_661_14
  have hr := e_661_14
  linear_combination hr

theorem publicBatchWrapper86_f12878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 63) = a (.wire 79 79) * a (.virt 15919) := by
  have c41028 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.1
  have c41029 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.1
  have c41030 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.1
  have e_661_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_15
  simp only [← c41028, ← c41029, ← c41030] at e_661_15
  have hr := e_661_15
  linear_combination hr

theorem publicBatchWrapper86_f12879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 67) = a (.wire 79 79) * a (.virt 15921) := by
  have c41031 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.1
  have c41032 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.1
  have c41033 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.1
  have e_661_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_16
  simp only [← c41031, ← c41032, ← c41033] at e_661_16
  have hr := e_661_16
  linear_combination hr

theorem publicBatchWrapper86_f12880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 71) = a (.wire 79 79) * a (.virt 15922) := by
  have c41034 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41035 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41036 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_17
  simp only [← c41034, ← c41035, ← c41036] at e_661_17
  have hr := e_661_17
  linear_combination hr

theorem publicBatchWrapper86_f12881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 75) = a (.wire 79 79) * a (.virt 15923) := by
  have c41037 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41038 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41039 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_18
  simp only [← c41037, ← c41038, ← c41039] at e_661_18
  have hr := e_661_18
  linear_combination hr

theorem publicBatchWrapper86_f12882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 79) = a (.wire 79 79) * a (.virt 15924) := by
  have c41040 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41041 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41042 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_19
  simp only [← c41040, ← c41041, ← c41042] at e_661_19
  have hr := e_661_19
  linear_combination hr

theorem publicBatchWrapper86_f12883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 3) = a (.wire 79 79) * a (.virt 15926) := by
  have c41043 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41044 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41045 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_0
  simp only [← c41043, ← c41044, ← c41045] at e_662_0
  have hr := e_662_0
  linear_combination hr

theorem publicBatchWrapper86_f12884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 7) = a (.wire 79 79) * a (.virt 15927) := by
  have c41046 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41047 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41048 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_1
  simp only [← c41046, ← c41047, ← c41048] at e_662_1
  have hr := e_662_1
  linear_combination hr

theorem publicBatchWrapper86_f12885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 11) = a (.wire 79 79) * a (.virt 15928) := by
  have c41049 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41050 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41051 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_2
  simp only [← c41049, ← c41050, ← c41051] at e_662_2
  have hr := e_662_2
  linear_combination hr

theorem publicBatchWrapper86_f12886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 15) = a (.wire 79 79) * a (.virt 15929) := by
  have c41052 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41053 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41054 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_3
  simp only [← c41052, ← c41053, ← c41054] at e_662_3
  have hr := e_662_3
  linear_combination hr

theorem publicBatchWrapper86_f12887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 19) = a (.wire 79 79) * a (.virt 15931) := by
  have c41055 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41056 := (publicBatchWrapper86_copies1283 a h).1
  have c41057 := (publicBatchWrapper86_copies1283 a h).2.1
  have e_662_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_4
  simp only [← c41055, ← c41056, ← c41057] at e_662_4
  have hr := e_662_4
  linear_combination hr

theorem publicBatchWrapper86_f12888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 23) = a (.wire 79 79) * a (.virt 15932) := by
  have c41058 := (publicBatchWrapper86_copies1283 a h).2.2.1
  have c41059 := (publicBatchWrapper86_copies1283 a h).2.2.2.1
  have c41060 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.1
  have e_662_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_5
  simp only [← c41058, ← c41059, ← c41060] at e_662_5
  have hr := e_662_5
  linear_combination hr

theorem publicBatchWrapper86_f12889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 27) = a (.wire 79 79) * a (.virt 15933) := by
  have c41061 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.1
  have c41062 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.1
  have c41063 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.1
  have e_662_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_6
  simp only [← c41061, ← c41062, ← c41063] at e_662_6
  have hr := e_662_6
  linear_combination hr

theorem publicBatchWrapper86_f12890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 31) = a (.wire 79 79) * a (.virt 15934) := by
  have c41064 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.1
  have c41065 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.1
  have c41066 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_662_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_7
  simp only [← c41064, ← c41065, ← c41066] at e_662_7
  have hr := e_662_7
  linear_combination hr

theorem publicBatchWrapper86_f12891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 35) = a (.wire 79 79) * a (.virt 15936) := by
  have c41067 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41068 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41069 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_8
  simp only [← c41067, ← c41068, ← c41069] at e_662_8
  have hr := e_662_8
  linear_combination hr

theorem publicBatchWrapper86_f12892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 39) = a (.wire 79 79) * a (.virt 15937) := by
  have c41070 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41071 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41072 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_9
  simp only [← c41070, ← c41071, ← c41072] at e_662_9
  have hr := e_662_9
  linear_combination hr

theorem publicBatchWrapper86_f12893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 43) = a (.wire 79 79) * a (.virt 15938) := by
  have c41073 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41074 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41075 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_10
  simp only [← c41073, ← c41074, ← c41075] at e_662_10
  have hr := e_662_10
  linear_combination hr

theorem publicBatchWrapper86_f12894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 47) = a (.wire 79 79) * a (.virt 15939) := by
  have c41076 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41077 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41078 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_11
  simp only [← c41076, ← c41077, ← c41078] at e_662_11
  have hr := e_662_11
  linear_combination hr

theorem publicBatchWrapper86_f12895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 51) = a (.wire 79 79) * a (.virt 15941) := by
  have c41079 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41080 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41081 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_12
  simp only [← c41079, ← c41080, ← c41081] at e_662_12
  have hr := e_662_12
  linear_combination hr

theorem publicBatchWrapper86_f12896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 55) = a (.wire 79 79) * a (.virt 15942) := by
  have c41082 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41083 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41084 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_13
  simp only [← c41082, ← c41083, ← c41084] at e_662_13
  have hr := e_662_13
  linear_combination hr

theorem publicBatchWrapper86_f12897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 59) = a (.wire 79 79) * a (.virt 15943) := by
  have c41085 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41086 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41087 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_662_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_14
  simp only [← c41085, ← c41086, ← c41087] at e_662_14
  have hr := e_662_14
  linear_combination hr

theorem publicBatchWrapper86_f12898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 63) = a (.wire 79 79) * a (.virt 15944) := by
  have c41088 := (publicBatchWrapper86_copies1284 a h).1
  have c41089 := (publicBatchWrapper86_copies1284 a h).2.1
  have c41090 := (publicBatchWrapper86_copies1284 a h).2.2.1
  have e_662_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_15
  simp only [← c41088, ← c41089, ← c41090] at e_662_15
  have hr := e_662_15
  linear_combination hr

theorem publicBatchWrapper86_f12899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 67) = a (.wire 79 79) * a (.virt 15946) := by
  have c41091 := (publicBatchWrapper86_copies1284 a h).2.2.2.1
  have c41092 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.1
  have c41093 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.1
  have e_662_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_16
  simp only [← c41091, ← c41092, ← c41093] at e_662_16
  have hr := e_662_16
  linear_combination hr

theorem publicBatchWrapper86_f12900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 71) = a (.wire 79 79) * a (.virt 15947) := by
  have c41094 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.1
  have c41095 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.1
  have c41096 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.1
  have e_662_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_17
  simp only [← c41094, ← c41095, ← c41096] at e_662_17
  have hr := e_662_17
  linear_combination hr

theorem publicBatchWrapper86_f12901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 75) = a (.wire 79 79) * a (.virt 15948) := by
  have c41097 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.1
  have c41098 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41099 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_18
  simp only [← c41097, ← c41098, ← c41099] at e_662_18
  have hr := e_662_18
  linear_combination hr

theorem publicBatchWrapper86_f12902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 79) = a (.wire 79 79) * a (.virt 15949) := by
  have c41100 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41101 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41102 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_19
  simp only [← c41100, ← c41101, ← c41102] at e_662_19
  have hr := e_662_19
  linear_combination hr

theorem publicBatchWrapper86_f12903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 3) = a (.wire 79 79) * a (.virt 15951) := by
  have c41103 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41104 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41105 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_0
  simp only [← c41103, ← c41104, ← c41105] at e_663_0
  have hr := e_663_0
  linear_combination hr

theorem publicBatchWrapper86_f12904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 7) = a (.wire 79 79) * a (.virt 15952) := by
  have c41106 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41107 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41108 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_1
  simp only [← c41106, ← c41107, ← c41108] at e_663_1
  have hr := e_663_1
  linear_combination hr

theorem publicBatchWrapper86_f12905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 11) = a (.wire 79 79) * a (.virt 15953) := by
  have c41109 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41110 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41111 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_2
  simp only [← c41109, ← c41110, ← c41111] at e_663_2
  have hr := e_663_2
  linear_combination hr

theorem publicBatchWrapper86_f12906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 15) = a (.wire 79 79) * a (.virt 15954) := by
  have c41112 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41113 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41114 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_3
  simp only [← c41112, ← c41113, ← c41114] at e_663_3
  have hr := e_663_3
  linear_combination hr

theorem publicBatchWrapper86_f12907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 19) = a (.wire 79 79) * a (.virt 15956) := by
  have c41115 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41116 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41117 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_4
  simp only [← c41115, ← c41116, ← c41117] at e_663_4
  have hr := e_663_4
  linear_combination hr

theorem publicBatchWrapper86_f12908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 23) = a (.wire 79 79) * a (.virt 15957) := by
  have c41118 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41119 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41120 := (publicBatchWrapper86_copies1285 a h).1
  have e_663_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_5
  simp only [← c41118, ← c41119, ← c41120] at e_663_5
  have hr := e_663_5
  linear_combination hr

theorem publicBatchWrapper86_f12909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 27) = a (.wire 79 79) * a (.virt 15958) := by
  have c41121 := (publicBatchWrapper86_copies1285 a h).2.1
  have c41122 := (publicBatchWrapper86_copies1285 a h).2.2.1
  have c41123 := (publicBatchWrapper86_copies1285 a h).2.2.2.1
  have e_663_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_6
  simp only [← c41121, ← c41122, ← c41123] at e_663_6
  have hr := e_663_6
  linear_combination hr

theorem publicBatchWrapper86_f12910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 31) = a (.wire 79 79) * a (.virt 15959) := by
  have c41124 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.1
  have c41125 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.1
  have c41126 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.1
  have e_663_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_7
  simp only [← c41124, ← c41125, ← c41126] at e_663_7
  have hr := e_663_7
  linear_combination hr

theorem publicBatchWrapper86_f12911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 35) = a (.wire 79 79) * a (.virt 15961) := by
  have c41127 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.1
  have c41128 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.1
  have c41129 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.1
  have e_663_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_8
  simp only [← c41127, ← c41128, ← c41129] at e_663_8
  have hr := e_663_8
  linear_combination hr

theorem publicBatchWrapper86_f12912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 39) = a (.wire 79 79) * a (.virt 15962) := by
  have c41130 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41131 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41132 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_9
  simp only [← c41130, ← c41131, ← c41132] at e_663_9
  have hr := e_663_9
  linear_combination hr

theorem publicBatchWrapper86_f12913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 43) = a (.wire 79 79) * a (.virt 15963) := by
  have c41133 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41134 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41135 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_10
  simp only [← c41133, ← c41134, ← c41135] at e_663_10
  have hr := e_663_10
  linear_combination hr

theorem publicBatchWrapper86_f12914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 47) = a (.wire 79 79) * a (.virt 15964) := by
  have c41136 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41137 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41138 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_11
  simp only [← c41136, ← c41137, ← c41138] at e_663_11
  have hr := e_663_11
  linear_combination hr

theorem publicBatchWrapper86_f12915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 51) = a (.wire 79 79) * a (.virt 15966) := by
  have c41139 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41140 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41141 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_12
  simp only [← c41139, ← c41140, ← c41141] at e_663_12
  have hr := e_663_12
  linear_combination hr

theorem publicBatchWrapper86_f12916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 55) = a (.wire 79 79) * a (.virt 15967) := by
  have c41142 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41143 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41144 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_13
  simp only [← c41142, ← c41143, ← c41144] at e_663_13
  have hr := e_663_13
  linear_combination hr

theorem publicBatchWrapper86_f12917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 59) = a (.wire 79 79) * a (.virt 15968) := by
  have c41145 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41146 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41147 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_14
  simp only [← c41145, ← c41146, ← c41147] at e_663_14
  have hr := e_663_14
  linear_combination hr

theorem publicBatchWrapper86_f12918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 63) = a (.wire 79 79) * a (.virt 15969) := by
  have c41148 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41149 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41150 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_15
  simp only [← c41148, ← c41149, ← c41150] at e_663_15
  have hr := e_663_15
  linear_combination hr

theorem publicBatchWrapper86_f12919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 67) = a (.wire 81 35) * a (.virt 16011) := by
  have c41151 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41152 := (publicBatchWrapper86_copies1286 a h).1
  have c41153 := (publicBatchWrapper86_copies1286 a h).2.1
  have e_663_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_16
  simp only [← c41151, ← c41152, ← c41153] at e_663_16
  have hr := e_663_16
  linear_combination hr

theorem publicBatchWrapper86_f12920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 71) = a (.wire 81 35) * a (.virt 16012) := by
  have c41154 := (publicBatchWrapper86_copies1286 a h).2.2.1
  have c41155 := (publicBatchWrapper86_copies1286 a h).2.2.2.1
  have c41156 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.1
  have e_663_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_17
  simp only [← c41154, ← c41155, ← c41156] at e_663_17
  have hr := e_663_17
  linear_combination hr

theorem publicBatchWrapper86_f12921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 75) = a (.wire 81 35) * a (.virt 16013) := by
  have c41157 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.1
  have c41158 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.1
  have c41159 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.1
  have e_663_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_18
  simp only [← c41157, ← c41158, ← c41159] at e_663_18
  have hr := e_663_18
  linear_combination hr

theorem publicBatchWrapper86_f12922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 79) = a (.wire 81 35) * a (.virt 16014) := by
  have c41160 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.1
  have c41161 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.1
  have c41162 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_663_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_19
  simp only [← c41160, ← c41161, ← c41162] at e_663_19
  have hr := e_663_19
  linear_combination hr

theorem publicBatchWrapper86_f12923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 3) = a (.wire 81 35) * a (.virt 16016) := by
  have c41163 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41164 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41165 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_0
  simp only [← c41163, ← c41164, ← c41165] at e_664_0
  have hr := e_664_0
  linear_combination hr

theorem publicBatchWrapper86_f12924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 7) = a (.wire 81 35) * a (.virt 16017) := by
  have c41166 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41167 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41168 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_1
  simp only [← c41166, ← c41167, ← c41168] at e_664_1
  have hr := e_664_1
  linear_combination hr

theorem publicBatchWrapper86_f12925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 11) = a (.wire 81 35) * a (.virt 16018) := by
  have c41169 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41170 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41171 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_2
  simp only [← c41169, ← c41170, ← c41171] at e_664_2
  have hr := e_664_2
  linear_combination hr

theorem publicBatchWrapper86_f12926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 15) = a (.wire 81 35) * a (.virt 16019) := by
  have c41172 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41173 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41174 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_3
  simp only [← c41172, ← c41173, ← c41174] at e_664_3
  have hr := e_664_3
  linear_combination hr

theorem publicBatchWrapper86_f12927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 19) = a (.wire 81 35) * a (.virt 16021) := by
  have c41175 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41176 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41177 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_4
  simp only [← c41175, ← c41176, ← c41177] at e_664_4
  have hr := e_664_4
  linear_combination hr

theorem publicBatchWrapper86_f12928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 23) = a (.wire 81 35) * a (.virt 16022) := by
  have c41178 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41179 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41180 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_5
  simp only [← c41178, ← c41179, ← c41180] at e_664_5
  have hr := e_664_5
  linear_combination hr

theorem publicBatchWrapper86_f12929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 27) = a (.wire 81 35) * a (.virt 16023) := by
  have c41181 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41182 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41183 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_664_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_6
  simp only [← c41181, ← c41182, ← c41183] at e_664_6
  have hr := e_664_6
  linear_combination hr

theorem publicBatchWrapper86_f12930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 31) = a (.wire 81 35) * a (.virt 16024) := by
  have c41184 := (publicBatchWrapper86_copies1287 a h).1
  have c41185 := (publicBatchWrapper86_copies1287 a h).2.1
  have c41186 := (publicBatchWrapper86_copies1287 a h).2.2.1
  have e_664_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_7
  simp only [← c41184, ← c41185, ← c41186] at e_664_7
  have hr := e_664_7
  linear_combination hr

theorem publicBatchWrapper86_f12931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 35) = a (.wire 81 35) * a (.virt 16026) := by
  have c41187 := (publicBatchWrapper86_copies1287 a h).2.2.2.1
  have c41188 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.1
  have c41189 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.1
  have e_664_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_8
  simp only [← c41187, ← c41188, ← c41189] at e_664_8
  have hr := e_664_8
  linear_combination hr

theorem publicBatchWrapper86_f12932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 39) = a (.wire 81 35) * a (.virt 16027) := by
  have c41190 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.1
  have c41191 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.1
  have c41192 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.1
  have e_664_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_9
  simp only [← c41190, ← c41191, ← c41192] at e_664_9
  have hr := e_664_9
  linear_combination hr

theorem publicBatchWrapper86_f12933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 43) = a (.wire 81 35) * a (.virt 16028) := by
  have c41193 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.1
  have c41194 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41195 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_10
  simp only [← c41193, ← c41194, ← c41195] at e_664_10
  have hr := e_664_10
  linear_combination hr

theorem publicBatchWrapper86_f12934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 47) = a (.wire 81 35) * a (.virt 16029) := by
  have c41196 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41197 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41198 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_11
  simp only [← c41196, ← c41197, ← c41198] at e_664_11
  have hr := e_664_11
  linear_combination hr

theorem publicBatchWrapper86_f12935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 51) = a (.wire 81 35) * a (.virt 16031) := by
  have c41199 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41200 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41201 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_12
  simp only [← c41199, ← c41200, ← c41201] at e_664_12
  have hr := e_664_12
  linear_combination hr

theorem publicBatchWrapper86_f12936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 55) = a (.wire 81 35) * a (.virt 16032) := by
  have c41202 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41203 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41204 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_13
  simp only [← c41202, ← c41203, ← c41204] at e_664_13
  have hr := e_664_13
  linear_combination hr

theorem publicBatchWrapper86_f12937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 59) = a (.wire 81 35) * a (.virt 16033) := by
  have c41205 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41206 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41207 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_14
  simp only [← c41205, ← c41206, ← c41207] at e_664_14
  have hr := e_664_14
  linear_combination hr

theorem publicBatchWrapper86_f12938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 63) = a (.wire 81 35) * a (.virt 16034) := by
  have c41208 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41209 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41210 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_15
  simp only [← c41208, ← c41209, ← c41210] at e_664_15
  have hr := e_664_15
  linear_combination hr

theorem publicBatchWrapper86_f12939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 67) = a (.wire 81 35) * a (.virt 16036) := by
  have c41211 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41212 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41213 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_16
  simp only [← c41211, ← c41212, ← c41213] at e_664_16
  have hr := e_664_16
  linear_combination hr

theorem publicBatchWrapper86_f12940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 71) = a (.wire 81 35) * a (.virt 16037) := by
  have c41214 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41215 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41216 := (publicBatchWrapper86_copies1288 a h).1
  have e_664_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_17
  simp only [← c41214, ← c41215, ← c41216] at e_664_17
  have hr := e_664_17
  linear_combination hr

theorem publicBatchWrapper86_f12941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 75) = a (.wire 81 35) * a (.virt 16038) := by
  have c41217 := (publicBatchWrapper86_copies1288 a h).2.1
  have c41218 := (publicBatchWrapper86_copies1288 a h).2.2.1
  have c41219 := (publicBatchWrapper86_copies1288 a h).2.2.2.1
  have e_664_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_18
  simp only [← c41217, ← c41218, ← c41219] at e_664_18
  have hr := e_664_18
  linear_combination hr

theorem publicBatchWrapper86_f12942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 79) = a (.wire 81 35) * a (.virt 16039) := by
  have c41220 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.1
  have c41221 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.1
  have c41222 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.1
  have e_664_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_19
  simp only [← c41220, ← c41221, ← c41222] at e_664_19
  have hr := e_664_19
  linear_combination hr

theorem publicBatchWrapper86_f12943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 3) = a (.wire 81 35) * a (.virt 16041) := by
  have c41223 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.1
  have c41224 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.1
  have c41225 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.1
  have e_665_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_0
  simp only [← c41223, ← c41224, ← c41225] at e_665_0
  have hr := e_665_0
  linear_combination hr

theorem publicBatchWrapper86_f12944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 7) = a (.wire 81 35) * a (.virt 16042) := by
  have c41226 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41227 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41228 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_1
  simp only [← c41226, ← c41227, ← c41228] at e_665_1
  have hr := e_665_1
  linear_combination hr

theorem publicBatchWrapper86_f12945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 11) = a (.wire 81 35) * a (.virt 16043) := by
  have c41229 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41230 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41231 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_2
  simp only [← c41229, ← c41230, ← c41231] at e_665_2
  have hr := e_665_2
  linear_combination hr

theorem publicBatchWrapper86_f12946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 15) = a (.wire 81 35) * a (.virt 16044) := by
  have c41232 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41233 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41234 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_3
  simp only [← c41232, ← c41233, ← c41234] at e_665_3
  have hr := e_665_3
  linear_combination hr

theorem publicBatchWrapper86_f12947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 19) = a (.wire 81 35) * a (.virt 16046) := by
  have c41235 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41236 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41237 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_4
  simp only [← c41235, ← c41236, ← c41237] at e_665_4
  have hr := e_665_4
  linear_combination hr

theorem publicBatchWrapper86_f12948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 23) = a (.wire 81 35) * a (.virt 16047) := by
  have c41238 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41239 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41240 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_5
  simp only [← c41238, ← c41239, ← c41240] at e_665_5
  have hr := e_665_5
  linear_combination hr

theorem publicBatchWrapper86_f12949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 27) = a (.wire 81 35) * a (.virt 16048) := by
  have c41241 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41242 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41243 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_6
  simp only [← c41241, ← c41242, ← c41243] at e_665_6
  have hr := e_665_6
  linear_combination hr

theorem publicBatchWrapper86_f12950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 31) = a (.wire 81 35) * a (.virt 16049) := by
  have c41244 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41245 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41246 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_7
  simp only [← c41244, ← c41245, ← c41246] at e_665_7
  have hr := e_665_7
  linear_combination hr

theorem publicBatchWrapper86_f12951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 35) = a (.wire 81 35) * a (.virt 16051) := by
  have c41247 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41248 := (publicBatchWrapper86_copies1289 a h).1
  have c41249 := (publicBatchWrapper86_copies1289 a h).2.1
  have e_665_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_8
  simp only [← c41247, ← c41248, ← c41249] at e_665_8
  have hr := e_665_8
  linear_combination hr

theorem publicBatchWrapper86_f12952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 39) = a (.wire 81 35) * a (.virt 16052) := by
  have c41250 := (publicBatchWrapper86_copies1289 a h).2.2.1
  have c41251 := (publicBatchWrapper86_copies1289 a h).2.2.2.1
  have c41252 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.1
  have e_665_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_9
  simp only [← c41250, ← c41251, ← c41252] at e_665_9
  have hr := e_665_9
  linear_combination hr

theorem publicBatchWrapper86_f12953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 43) = a (.wire 81 35) * a (.virt 16053) := by
  have c41253 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.1
  have c41254 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.1
  have c41255 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.1
  have e_665_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_10
  simp only [← c41253, ← c41254, ← c41255] at e_665_10
  have hr := e_665_10
  linear_combination hr

theorem publicBatchWrapper86_f12954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 47) = a (.wire 81 35) * a (.virt 16054) := by
  have c41256 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.1
  have c41257 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.1
  have c41258 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_665_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_11
  simp only [← c41256, ← c41257, ← c41258] at e_665_11
  have hr := e_665_11
  linear_combination hr

theorem publicBatchWrapper86_f12955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 51) = a (.wire 81 35) * a (.virt 16056) := by
  have c41259 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41260 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41261 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_12
  simp only [← c41259, ← c41260, ← c41261] at e_665_12
  have hr := e_665_12
  linear_combination hr

theorem publicBatchWrapper86_f12956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 55) = a (.wire 81 35) * a (.virt 16057) := by
  have c41262 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41263 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41264 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_13
  simp only [← c41262, ← c41263, ← c41264] at e_665_13
  have hr := e_665_13
  linear_combination hr

theorem publicBatchWrapper86_f12957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 59) = a (.wire 81 35) * a (.virt 16058) := by
  have c41265 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41266 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41267 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_14
  simp only [← c41265, ← c41266, ← c41267] at e_665_14
  have hr := e_665_14
  linear_combination hr

theorem publicBatchWrapper86_f12958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 63) = a (.wire 81 35) * a (.virt 16059) := by
  have c41268 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41269 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41270 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_15
  simp only [← c41268, ← c41269, ← c41270] at e_665_15
  have hr := e_665_15
  linear_combination hr

theorem publicBatchWrapper86_f12959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 67) = a (.wire 81 35) * a (.virt 16061) := by
  have c41271 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41272 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41273 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_16
  simp only [← c41271, ← c41272, ← c41273] at e_665_16
  have hr := e_665_16
  linear_combination hr

theorem publicBatchWrapper86_f12960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 71) = a (.wire 81 35) * a (.virt 16062) := by
  have c41274 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41275 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41276 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_17
  simp only [← c41274, ← c41275, ← c41276] at e_665_17
  have hr := e_665_17
  linear_combination hr

theorem publicBatchWrapper86_f12961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 75) = a (.wire 81 35) * a (.virt 16063) := by
  have c41277 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41278 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41279 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_665_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_18
  simp only [← c41277, ← c41278, ← c41279] at e_665_18
  have hr := e_665_18
  linear_combination hr

theorem publicBatchWrapper86_f12962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 79) = a (.wire 81 35) * a (.virt 16064) := by
  have c41280 := (publicBatchWrapper86_copies1290 a h).1
  have c41281 := (publicBatchWrapper86_copies1290 a h).2.1
  have c41282 := (publicBatchWrapper86_copies1290 a h).2.2.1
  have e_665_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_19
  simp only [← c41280, ← c41281, ← c41282] at e_665_19
  have hr := e_665_19
  linear_combination hr

theorem publicBatchWrapper86_f12963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 3) = a (.wire 81 35) * a (.virt 16066) := by
  have c41283 := (publicBatchWrapper86_copies1290 a h).2.2.2.1
  have c41284 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.1
  have c41285 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.1
  have e_666_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_0
  simp only [← c41283, ← c41284, ← c41285] at e_666_0
  have hr := e_666_0
  linear_combination hr

theorem publicBatchWrapper86_f12964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 7) = a (.wire 81 35) * a (.virt 16067) := by
  have c41286 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.1
  have c41287 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.1
  have c41288 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.1
  have e_666_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_1
  simp only [← c41286, ← c41287, ← c41288] at e_666_1
  have hr := e_666_1
  linear_combination hr

theorem publicBatchWrapper86_f12965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 11) = a (.wire 81 35) * a (.virt 16068) := by
  have c41289 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.1
  have c41290 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41291 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_2
  simp only [← c41289, ← c41290, ← c41291] at e_666_2
  have hr := e_666_2
  linear_combination hr

theorem publicBatchWrapper86_f12966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 15) = a (.wire 81 35) * a (.virt 16069) := by
  have c41292 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41293 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41294 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_3
  simp only [← c41292, ← c41293, ← c41294] at e_666_3
  have hr := e_666_3
  linear_combination hr

theorem publicBatchWrapper86_f12967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 19) = a (.wire 81 35) * a (.virt 16071) := by
  have c41295 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41296 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41297 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_4
  simp only [← c41295, ← c41296, ← c41297] at e_666_4
  have hr := e_666_4
  linear_combination hr

theorem publicBatchWrapper86_f12968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 23) = a (.wire 81 35) * a (.virt 16072) := by
  have c41298 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41299 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41300 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_5
  simp only [← c41298, ← c41299, ← c41300] at e_666_5
  have hr := e_666_5
  linear_combination hr

theorem publicBatchWrapper86_f12969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 27) = a (.wire 81 35) * a (.virt 16073) := by
  have c41301 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41302 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41303 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_6
  simp only [← c41301, ← c41302, ← c41303] at e_666_6
  have hr := e_666_6
  linear_combination hr

theorem publicBatchWrapper86_f12970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 31) = a (.wire 81 35) * a (.virt 16074) := by
  have c41304 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41305 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41306 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_7
  simp only [← c41304, ← c41305, ← c41306] at e_666_7
  have hr := e_666_7
  linear_combination hr

theorem publicBatchWrapper86_f12971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 35) = a (.wire 81 35) * a (.virt 16076) := by
  have c41307 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41308 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41309 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_8
  simp only [← c41307, ← c41308, ← c41309] at e_666_8
  have hr := e_666_8
  linear_combination hr

theorem publicBatchWrapper86_f12972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 39) = a (.wire 81 35) * a (.virt 16077) := by
  have c41310 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41311 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41312 := (publicBatchWrapper86_copies1291 a h).1
  have e_666_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_9
  simp only [← c41310, ← c41311, ← c41312] at e_666_9
  have hr := e_666_9
  linear_combination hr

theorem publicBatchWrapper86_f12973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 43) = a (.wire 81 35) * a (.virt 16078) := by
  have c41313 := (publicBatchWrapper86_copies1291 a h).2.1
  have c41314 := (publicBatchWrapper86_copies1291 a h).2.2.1
  have c41315 := (publicBatchWrapper86_copies1291 a h).2.2.2.1
  have e_666_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_10
  simp only [← c41313, ← c41314, ← c41315] at e_666_10
  have hr := e_666_10
  linear_combination hr

theorem publicBatchWrapper86_f12974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 47) = a (.wire 81 35) * a (.virt 16079) := by
  have c41316 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.1
  have c41317 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.1
  have c41318 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.1
  have e_666_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_11
  simp only [← c41316, ← c41317, ← c41318] at e_666_11
  have hr := e_666_11
  linear_combination hr

theorem publicBatchWrapper86_f12975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 51) = a (.wire 81 35) * a (.virt 16081) := by
  have c41319 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.1
  have c41320 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.1
  have c41321 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.1
  have e_666_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_12
  simp only [← c41319, ← c41320, ← c41321] at e_666_12
  have hr := e_666_12
  linear_combination hr

theorem publicBatchWrapper86_f12976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 55) = a (.wire 81 35) * a (.virt 16082) := by
  have c41322 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41323 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41324 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_13
  simp only [← c41322, ← c41323, ← c41324] at e_666_13
  have hr := e_666_13
  linear_combination hr

theorem publicBatchWrapper86_f12977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 59) = a (.wire 81 35) * a (.virt 16083) := by
  have c41325 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41326 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41327 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_14
  simp only [← c41325, ← c41326, ← c41327] at e_666_14
  have hr := e_666_14
  linear_combination hr

theorem publicBatchWrapper86_f12978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 63) = a (.wire 81 35) * a (.virt 16084) := by
  have c41328 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41329 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41330 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_15
  simp only [← c41328, ← c41329, ← c41330] at e_666_15
  have hr := e_666_15
  linear_combination hr

theorem publicBatchWrapper86_f12979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 67) = a (.wire 81 35) * a (.virt 16086) := by
  have c41331 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41332 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41333 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_16
  simp only [← c41331, ← c41332, ← c41333] at e_666_16
  have hr := e_666_16
  linear_combination hr

theorem publicBatchWrapper86_f12980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 71) = a (.wire 81 35) * a (.virt 16087) := by
  have c41334 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41335 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41336 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_17
  simp only [← c41334, ← c41335, ← c41336] at e_666_17
  have hr := e_666_17
  linear_combination hr

theorem publicBatchWrapper86_f12981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 75) = a (.wire 81 35) * a (.virt 16088) := by
  have c41337 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41338 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41339 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_18
  simp only [← c41337, ← c41338, ← c41339] at e_666_18
  have hr := e_666_18
  linear_combination hr

theorem publicBatchWrapper86_f12982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 79) = a (.wire 81 35) * a (.virt 16089) := by
  have c41340 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41341 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41342 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_19
  simp only [← c41340, ← c41341, ← c41342] at e_666_19
  have hr := e_666_19
  linear_combination hr

theorem publicBatchWrapper86_f12983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 3) = a (.wire 81 35) * a (.virt 16091) := by
  have c41343 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41344 := (publicBatchWrapper86_copies1292 a h).1
  have c41345 := (publicBatchWrapper86_copies1292 a h).2.1
  have e_667_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_0
  simp only [← c41343, ← c41344, ← c41345] at e_667_0
  have hr := e_667_0
  linear_combination hr

theorem publicBatchWrapper86_f12984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 7) = a (.wire 81 35) * a (.virt 16092) := by
  have c41346 := (publicBatchWrapper86_copies1292 a h).2.2.1
  have c41347 := (publicBatchWrapper86_copies1292 a h).2.2.2.1
  have c41348 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.1
  have e_667_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_1
  simp only [← c41346, ← c41347, ← c41348] at e_667_1
  have hr := e_667_1
  linear_combination hr

theorem publicBatchWrapper86_f12985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 11) = a (.wire 81 35) * a (.virt 16093) := by
  have c41349 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.1
  have c41350 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.1
  have c41351 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.1
  have e_667_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_2
  simp only [← c41349, ← c41350, ← c41351] at e_667_2
  have hr := e_667_2
  linear_combination hr

theorem publicBatchWrapper86_f12986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 15) = a (.wire 81 35) * a (.virt 16094) := by
  have c41352 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.1
  have c41353 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.1
  have c41354 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_667_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_3
  simp only [← c41352, ← c41353, ← c41354] at e_667_3
  have hr := e_667_3
  linear_combination hr

theorem publicBatchWrapper86_f12987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 19) = a (.wire 81 35) * a (.virt 16096) := by
  have c41355 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41356 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41357 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_4
  simp only [← c41355, ← c41356, ← c41357] at e_667_4
  have hr := e_667_4
  linear_combination hr

theorem publicBatchWrapper86_f12988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 23) = a (.wire 81 35) * a (.virt 16097) := by
  have c41358 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41359 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41360 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_5
  simp only [← c41358, ← c41359, ← c41360] at e_667_5
  have hr := e_667_5
  linear_combination hr

theorem publicBatchWrapper86_f12989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 27) = a (.wire 81 35) * a (.virt 16098) := by
  have c41361 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41362 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41363 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_6
  simp only [← c41361, ← c41362, ← c41363] at e_667_6
  have hr := e_667_6
  linear_combination hr

theorem publicBatchWrapper86_f12990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 31) = a (.wire 81 35) * a (.virt 16099) := by
  have c41364 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41365 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41366 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_7
  simp only [← c41364, ← c41365, ← c41366] at e_667_7
  have hr := e_667_7
  linear_combination hr

theorem publicBatchWrapper86_f12991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 35) = a (.wire 81 35) * a (.virt 16101) := by
  have c41367 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41368 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41369 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_8
  simp only [← c41367, ← c41368, ← c41369] at e_667_8
  have hr := e_667_8
  linear_combination hr

theorem publicBatchWrapper86_f12992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 39) = a (.wire 81 35) * a (.virt 16102) := by
  have c41370 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41371 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41372 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_9
  simp only [← c41370, ← c41371, ← c41372] at e_667_9
  have hr := e_667_9
  linear_combination hr

theorem publicBatchWrapper86_f12993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 43) = a (.wire 81 35) * a (.virt 16103) := by
  have c41373 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41374 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41375 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_667_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_10
  simp only [← c41373, ← c41374, ← c41375] at e_667_10
  have hr := e_667_10
  linear_combination hr

theorem publicBatchWrapper86_f12994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 47) = a (.wire 81 35) * a (.virt 16104) := by
  have c41376 := (publicBatchWrapper86_copies1293 a h).1
  have c41377 := (publicBatchWrapper86_copies1293 a h).2.1
  have c41378 := (publicBatchWrapper86_copies1293 a h).2.2.1
  have e_667_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_11
  simp only [← c41376, ← c41377, ← c41378] at e_667_11
  have hr := e_667_11
  linear_combination hr

theorem publicBatchWrapper86_f12995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 51) = a (.wire 81 35) * a (.virt 16106) := by
  have c41379 := (publicBatchWrapper86_copies1293 a h).2.2.2.1
  have c41380 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.1
  have c41381 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.1
  have e_667_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_12
  simp only [← c41379, ← c41380, ← c41381] at e_667_12
  have hr := e_667_12
  linear_combination hr

theorem publicBatchWrapper86_f12996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 55) = a (.wire 81 35) * a (.virt 16107) := by
  have c41382 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.1
  have c41383 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.1
  have c41384 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.1
  have e_667_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_13
  simp only [← c41382, ← c41383, ← c41384] at e_667_13
  have hr := e_667_13
  linear_combination hr

theorem publicBatchWrapper86_f12997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 59) = a (.wire 81 35) * a (.virt 16108) := by
  have c41385 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.1
  have c41386 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41387 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_14
  simp only [← c41385, ← c41386, ← c41387] at e_667_14
  have hr := e_667_14
  linear_combination hr

theorem publicBatchWrapper86_f12998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 63) = a (.wire 81 35) * a (.virt 16109) := by
  have c41388 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41389 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41390 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_15
  simp only [← c41388, ← c41389, ← c41390] at e_667_15
  have hr := e_667_15
  linear_combination hr

theorem publicBatchWrapper86_f12999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 67) = a (.wire 81 35) * a (.virt 16111) := by
  have c41391 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41392 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41393 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_16
  simp only [← c41391, ← c41392, ← c41393] at e_667_16
  have hr := e_667_16
  linear_combination hr

theorem publicBatchWrapper86_f13000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 71) = a (.wire 81 35) * a (.virt 16112) := by
  have c41394 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41395 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41396 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_17
  simp only [← c41394, ← c41395, ← c41396] at e_667_17
  have hr := e_667_17
  linear_combination hr

theorem publicBatchWrapper86_f13001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 75) = a (.wire 81 35) * a (.virt 16113) := by
  have c41397 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41398 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41399 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_18
  simp only [← c41397, ← c41398, ← c41399] at e_667_18
  have hr := e_667_18
  linear_combination hr

theorem publicBatchWrapper86_f13002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 79) = a (.wire 81 35) * a (.virt 16114) := by
  have c41400 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41401 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41402 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_19
  simp only [← c41400, ← c41401, ← c41402] at e_667_19
  have hr := e_667_19
  linear_combination hr

theorem publicBatchWrapper86_f13003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 3) = a (.wire 81 35) * a (.virt 16116) := by
  have c41403 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41404 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41405 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_0
  simp only [← c41403, ← c41404, ← c41405] at e_668_0
  have hr := e_668_0
  linear_combination hr

theorem publicBatchWrapper86_f13004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 7) = a (.wire 81 35) * a (.virt 16117) := by
  have c41406 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41407 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41408 := (publicBatchWrapper86_copies1294 a h).1
  have e_668_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_1
  simp only [← c41406, ← c41407, ← c41408] at e_668_1
  have hr := e_668_1
  linear_combination hr

theorem publicBatchWrapper86_f13005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 11) = a (.wire 81 35) * a (.virt 16118) := by
  have c41409 := (publicBatchWrapper86_copies1294 a h).2.1
  have c41410 := (publicBatchWrapper86_copies1294 a h).2.2.1
  have c41411 := (publicBatchWrapper86_copies1294 a h).2.2.2.1
  have e_668_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_2
  simp only [← c41409, ← c41410, ← c41411] at e_668_2
  have hr := e_668_2
  linear_combination hr

theorem publicBatchWrapper86_f13006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 15) = a (.wire 81 35) * a (.virt 16119) := by
  have c41412 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.1
  have c41413 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.1
  have c41414 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.1
  have e_668_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_3
  simp only [← c41412, ← c41413, ← c41414] at e_668_3
  have hr := e_668_3
  linear_combination hr

theorem publicBatchWrapper86_f13007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 19) = a (.wire 81 35) * a (.virt 16121) := by
  have c41415 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.1
  have c41416 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.1
  have c41417 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.1
  have e_668_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_4
  simp only [← c41415, ← c41416, ← c41417] at e_668_4
  have hr := e_668_4
  linear_combination hr

theorem publicBatchWrapper86_f13008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 23) = a (.wire 81 35) * a (.virt 16122) := by
  have c41418 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41419 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41420 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_5
  simp only [← c41418, ← c41419, ← c41420] at e_668_5
  have hr := e_668_5
  linear_combination hr

theorem publicBatchWrapper86_f13009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 27) = a (.wire 81 35) * a (.virt 16123) := by
  have c41421 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41422 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41423 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_6
  simp only [← c41421, ← c41422, ← c41423] at e_668_6
  have hr := e_668_6
  linear_combination hr

theorem publicBatchWrapper86_f13010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 31) = a (.wire 81 35) * a (.virt 16124) := by
  have c41424 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41425 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41426 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_7
  simp only [← c41424, ← c41425, ← c41426] at e_668_7
  have hr := e_668_7
  linear_combination hr

theorem publicBatchWrapper86_f13011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 35) = a (.wire 81 35) * a (.virt 16126) := by
  have c41427 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41428 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41429 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_8
  simp only [← c41427, ← c41428, ← c41429] at e_668_8
  have hr := e_668_8
  linear_combination hr

theorem publicBatchWrapper86_f13012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 39) = a (.wire 81 35) * a (.virt 16127) := by
  have c41430 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41431 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41432 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_9
  simp only [← c41430, ← c41431, ← c41432] at e_668_9
  have hr := e_668_9
  linear_combination hr

theorem publicBatchWrapper86_f13013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 43) = a (.wire 81 35) * a (.virt 16128) := by
  have c41433 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41434 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41435 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_10
  simp only [← c41433, ← c41434, ← c41435] at e_668_10
  have hr := e_668_10
  linear_combination hr

theorem publicBatchWrapper86_f13014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 47) = a (.wire 81 35) * a (.virt 16129) := by
  have c41436 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41437 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41438 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_11
  simp only [← c41436, ← c41437, ← c41438] at e_668_11
  have hr := e_668_11
  linear_combination hr

theorem publicBatchWrapper86_f13015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 51) = a (.wire 81 35) * a (.virt 16131) := by
  have c41439 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41440 := (publicBatchWrapper86_copies1295 a h).1
  have c41441 := (publicBatchWrapper86_copies1295 a h).2.1
  have e_668_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_12
  simp only [← c41439, ← c41440, ← c41441] at e_668_12
  have hr := e_668_12
  linear_combination hr

theorem publicBatchWrapper86_f13016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 55) = a (.wire 81 35) * a (.virt 16132) := by
  have c41442 := (publicBatchWrapper86_copies1295 a h).2.2.1
  have c41443 := (publicBatchWrapper86_copies1295 a h).2.2.2.1
  have c41444 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.1
  have e_668_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_13
  simp only [← c41442, ← c41443, ← c41444] at e_668_13
  have hr := e_668_13
  linear_combination hr

theorem publicBatchWrapper86_f13017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 59) = a (.wire 81 35) * a (.virt 16133) := by
  have c41445 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.1
  have c41446 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.1
  have c41447 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.1
  have e_668_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_14
  simp only [← c41445, ← c41446, ← c41447] at e_668_14
  have hr := e_668_14
  linear_combination hr

theorem publicBatchWrapper86_f13018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 63) = a (.wire 81 35) * a (.virt 16134) := by
  have c41448 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.1
  have c41449 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.1
  have c41450 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_668_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_15
  simp only [← c41448, ← c41449, ← c41450] at e_668_15
  have hr := e_668_15
  linear_combination hr

theorem publicBatchWrapper86_f13019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 67) = a (.wire 81 35) * a (.virt 16136) := by
  have c41451 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41452 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41453 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_16
  simp only [← c41451, ← c41452, ← c41453] at e_668_16
  have hr := e_668_16
  linear_combination hr

theorem publicBatchWrapper86_f13020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 71) = a (.wire 81 35) * a (.virt 16137) := by
  have c41454 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41455 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41456 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_17
  simp only [← c41454, ← c41455, ← c41456] at e_668_17
  have hr := e_668_17
  linear_combination hr

theorem publicBatchWrapper86_f13021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 75) = a (.wire 81 35) * a (.virt 16138) := by
  have c41457 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41458 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41459 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_18
  simp only [← c41457, ← c41458, ← c41459] at e_668_18
  have hr := e_668_18
  linear_combination hr

theorem publicBatchWrapper86_f13022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 79) = a (.wire 81 35) * a (.virt 16139) := by
  have c41460 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41461 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41462 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_19
  simp only [← c41460, ← c41461, ← c41462] at e_668_19
  have hr := e_668_19
  linear_combination hr

theorem publicBatchWrapper86_f13023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 3) = a (.wire 81 35) * a (.virt 16141) := by
  have c41463 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41464 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41465 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_0
  simp only [← c41463, ← c41464, ← c41465] at e_669_0
  have hr := e_669_0
  linear_combination hr

theorem publicBatchWrapper86_f13024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 7) = a (.wire 81 35) * a (.virt 16142) := by
  have c41466 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41467 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41468 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_1
  simp only [← c41466, ← c41467, ← c41468] at e_669_1
  have hr := e_669_1
  linear_combination hr

theorem publicBatchWrapper86_f13025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 11) = a (.wire 81 35) * a (.virt 16143) := by
  have c41469 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41470 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41471 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_669_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_2
  simp only [← c41469, ← c41470, ← c41471] at e_669_2
  have hr := e_669_2
  linear_combination hr

theorem publicBatchWrapper86_f13026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 15) = a (.wire 81 35) * a (.virt 16144) := by
  have c41472 := (publicBatchWrapper86_copies1296 a h).1
  have c41473 := (publicBatchWrapper86_copies1296 a h).2.1
  have c41474 := (publicBatchWrapper86_copies1296 a h).2.2.1
  have e_669_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_3
  simp only [← c41472, ← c41473, ← c41474] at e_669_3
  have hr := e_669_3
  linear_combination hr

theorem publicBatchWrapper86_f13027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 19) = a (.wire 81 35) * a (.virt 16146) := by
  have c41475 := (publicBatchWrapper86_copies1296 a h).2.2.2.1
  have c41476 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.1
  have c41477 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.1
  have e_669_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_4
  simp only [← c41475, ← c41476, ← c41477] at e_669_4
  have hr := e_669_4
  linear_combination hr

theorem publicBatchWrapper86_f13028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 23) = a (.wire 81 35) * a (.virt 16147) := by
  have c41478 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.1
  have c41479 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.1
  have c41480 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.1
  have e_669_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_5
  simp only [← c41478, ← c41479, ← c41480] at e_669_5
  have hr := e_669_5
  linear_combination hr

theorem publicBatchWrapper86_f13029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 27) = a (.wire 81 35) * a (.virt 16148) := by
  have c41481 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.1
  have c41482 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41483 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_6
  simp only [← c41481, ← c41482, ← c41483] at e_669_6
  have hr := e_669_6
  linear_combination hr

theorem publicBatchWrapper86_f13030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 31) = a (.wire 81 35) * a (.virt 16149) := by
  have c41484 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41485 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41486 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_7
  simp only [← c41484, ← c41485, ← c41486] at e_669_7
  have hr := e_669_7
  linear_combination hr

theorem publicBatchWrapper86_f13031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 35) = a (.wire 81 35) * a (.virt 16151) := by
  have c41487 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41488 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41489 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_8
  simp only [← c41487, ← c41488, ← c41489] at e_669_8
  have hr := e_669_8
  linear_combination hr

theorem publicBatchWrapper86_f13032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 39) = a (.wire 81 35) * a (.virt 16152) := by
  have c41490 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41491 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41492 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_9
  simp only [← c41490, ← c41491, ← c41492] at e_669_9
  have hr := e_669_9
  linear_combination hr

theorem publicBatchWrapper86_f13033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 43) = a (.wire 81 35) * a (.virt 16153) := by
  have c41493 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41494 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41495 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_10
  simp only [← c41493, ← c41494, ← c41495] at e_669_10
  have hr := e_669_10
  linear_combination hr

theorem publicBatchWrapper86_f13034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 47) = a (.wire 81 35) * a (.virt 16154) := by
  have c41496 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41497 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41498 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_11
  simp only [← c41496, ← c41497, ← c41498] at e_669_11
  have hr := e_669_11
  linear_combination hr

theorem publicBatchWrapper86_f13035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 51) = a (.wire 81 35) * a (.virt 16156) := by
  have c41499 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41500 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41501 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_12
  simp only [← c41499, ← c41500, ← c41501] at e_669_12
  have hr := e_669_12
  linear_combination hr

theorem publicBatchWrapper86_f13036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 55) = a (.wire 81 35) * a (.virt 16157) := by
  have c41502 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41503 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41504 := (publicBatchWrapper86_copies1297 a h).1
  have e_669_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_13
  simp only [← c41502, ← c41503, ← c41504] at e_669_13
  have hr := e_669_13
  linear_combination hr

theorem publicBatchWrapper86_f13037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 59) = a (.wire 81 35) * a (.virt 16158) := by
  have c41505 := (publicBatchWrapper86_copies1297 a h).2.1
  have c41506 := (publicBatchWrapper86_copies1297 a h).2.2.1
  have c41507 := (publicBatchWrapper86_copies1297 a h).2.2.2.1
  have e_669_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_14
  simp only [← c41505, ← c41506, ← c41507] at e_669_14
  have hr := e_669_14
  linear_combination hr

theorem publicBatchWrapper86_f13038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 63) = a (.wire 81 35) * a (.virt 16159) := by
  have c41508 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.1
  have c41509 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.1
  have c41510 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.1
  have e_669_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_15
  simp only [← c41508, ← c41509, ← c41510] at e_669_15
  have hr := e_669_15
  linear_combination hr

theorem publicBatchWrapper86_f13039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 67) = a (.wire 81 35) * a (.virt 16161) := by
  have c41511 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.1
  have c41512 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.1
  have c41513 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.1
  have e_669_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_16
  simp only [← c41511, ← c41512, ← c41513] at e_669_16
  have hr := e_669_16
  linear_combination hr

theorem publicBatchWrapper86_f13040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 71) = a (.wire 81 35) * a (.virt 16162) := by
  have c41514 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41515 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41516 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_17
  simp only [← c41514, ← c41515, ← c41516] at e_669_17
  have hr := e_669_17
  linear_combination hr

theorem publicBatchWrapper86_f13041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 75) = a (.wire 81 35) * a (.virt 16163) := by
  have c41517 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41518 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41519 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_18
  simp only [← c41517, ← c41518, ← c41519] at e_669_18
  have hr := e_669_18
  linear_combination hr

theorem publicBatchWrapper86_f13042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 79) = a (.wire 81 35) * a (.virt 16164) := by
  have c41520 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41521 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41522 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_19
  simp only [← c41520, ← c41521, ← c41522] at e_669_19
  have hr := e_669_19
  linear_combination hr

theorem publicBatchWrapper86_f13043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 3) = a (.wire 81 35) * a (.virt 16166) := by
  have c41523 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41524 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41525 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_0
  simp only [← c41523, ← c41524, ← c41525] at e_670_0
  have hr := e_670_0
  linear_combination hr

theorem publicBatchWrapper86_f13044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 7) = a (.wire 81 35) * a (.virt 16167) := by
  have c41526 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41527 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41528 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_1
  simp only [← c41526, ← c41527, ← c41528] at e_670_1
  have hr := e_670_1
  linear_combination hr

theorem publicBatchWrapper86_f13045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 11) = a (.wire 81 35) * a (.virt 16168) := by
  have c41529 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41530 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41531 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_2
  simp only [← c41529, ← c41530, ← c41531] at e_670_2
  have hr := e_670_2
  linear_combination hr

theorem publicBatchWrapper86_f13046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 15) = a (.wire 81 35) * a (.virt 16169) := by
  have c41532 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41533 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41534 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_3
  simp only [← c41532, ← c41533, ← c41534] at e_670_3
  have hr := e_670_3
  linear_combination hr

theorem publicBatchWrapper86_f13047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 19) = a (.wire 81 71) * a (.virt 16211) := by
  have c41535 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41536 := (publicBatchWrapper86_copies1298 a h).1
  have c41537 := (publicBatchWrapper86_copies1298 a h).2.1
  have e_670_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_4
  simp only [← c41535, ← c41536, ← c41537] at e_670_4
  have hr := e_670_4
  linear_combination hr

theorem publicBatchWrapper86_f13048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 23) = a (.wire 81 71) * a (.virt 16212) := by
  have c41538 := (publicBatchWrapper86_copies1298 a h).2.2.1
  have c41539 := (publicBatchWrapper86_copies1298 a h).2.2.2.1
  have c41540 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.1
  have e_670_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_5
  simp only [← c41538, ← c41539, ← c41540] at e_670_5
  have hr := e_670_5
  linear_combination hr

theorem publicBatchWrapper86_f13049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 27) = a (.wire 81 71) * a (.virt 16213) := by
  have c41541 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.1
  have c41542 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.1
  have c41543 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.1
  have e_670_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_6
  simp only [← c41541, ← c41542, ← c41543] at e_670_6
  have hr := e_670_6
  linear_combination hr

theorem publicBatchWrapper86_f13050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 31) = a (.wire 81 71) * a (.virt 16214) := by
  have c41544 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.1
  have c41545 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.1
  have c41546 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_670_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_7
  simp only [← c41544, ← c41545, ← c41546] at e_670_7
  have hr := e_670_7
  linear_combination hr

theorem publicBatchWrapper86_f13051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 35) = a (.wire 81 71) * a (.virt 16216) := by
  have c41547 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41548 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41549 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_8
  simp only [← c41547, ← c41548, ← c41549] at e_670_8
  have hr := e_670_8
  linear_combination hr

theorem publicBatchWrapper86_f13052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 39) = a (.wire 81 71) * a (.virt 16217) := by
  have c41550 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41551 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41552 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_9
  simp only [← c41550, ← c41551, ← c41552] at e_670_9
  have hr := e_670_9
  linear_combination hr

theorem publicBatchWrapper86_f13053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 43) = a (.wire 81 71) * a (.virt 16218) := by
  have c41553 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41554 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41555 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_10
  simp only [← c41553, ← c41554, ← c41555] at e_670_10
  have hr := e_670_10
  linear_combination hr

theorem publicBatchWrapper86_f13054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 47) = a (.wire 81 71) * a (.virt 16219) := by
  have c41556 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41557 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41558 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_11
  simp only [← c41556, ← c41557, ← c41558] at e_670_11
  have hr := e_670_11
  linear_combination hr

theorem publicBatchWrapper86_f13055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 51) = a (.wire 81 71) * a (.virt 16221) := by
  have c41559 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41560 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41561 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_12
  simp only [← c41559, ← c41560, ← c41561] at e_670_12
  have hr := e_670_12
  linear_combination hr

theorem publicBatchWrapper86_f13056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 55) = a (.wire 81 71) * a (.virt 16222) := by
  have c41562 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41563 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41564 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_13
  simp only [← c41562, ← c41563, ← c41564] at e_670_13
  have hr := e_670_13
  linear_combination hr

theorem publicBatchWrapper86_f13057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 59) = a (.wire 81 71) * a (.virt 16223) := by
  have c41565 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41566 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41567 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_670_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_14
  simp only [← c41565, ← c41566, ← c41567] at e_670_14
  have hr := e_670_14
  linear_combination hr

theorem publicBatchWrapper86_f13058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 63) = a (.wire 81 71) * a (.virt 16224) := by
  have c41568 := (publicBatchWrapper86_copies1299 a h).1
  have c41569 := (publicBatchWrapper86_copies1299 a h).2.1
  have c41570 := (publicBatchWrapper86_copies1299 a h).2.2.1
  have e_670_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_15
  simp only [← c41568, ← c41569, ← c41570] at e_670_15
  have hr := e_670_15
  linear_combination hr

theorem publicBatchWrapper86_f13059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 67) = a (.wire 81 71) * a (.virt 16226) := by
  have c41571 := (publicBatchWrapper86_copies1299 a h).2.2.2.1
  have c41572 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.1
  have c41573 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.1
  have e_670_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_16
  simp only [← c41571, ← c41572, ← c41573] at e_670_16
  have hr := e_670_16
  linear_combination hr

theorem publicBatchWrapper86_f13060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 71) = a (.wire 81 71) * a (.virt 16227) := by
  have c41574 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.1
  have c41575 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.1
  have c41576 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.1
  have e_670_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_17
  simp only [← c41574, ← c41575, ← c41576] at e_670_17
  have hr := e_670_17
  linear_combination hr

theorem publicBatchWrapper86_f13061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 75) = a (.wire 81 71) * a (.virt 16228) := by
  have c41577 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.1
  have c41578 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41579 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_18
  simp only [← c41577, ← c41578, ← c41579] at e_670_18
  have hr := e_670_18
  linear_combination hr

theorem publicBatchWrapper86_f13062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 79) = a (.wire 81 71) * a (.virt 16229) := by
  have c41580 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41581 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41582 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_19
  simp only [← c41580, ← c41581, ← c41582] at e_670_19
  have hr := e_670_19
  linear_combination hr

theorem publicBatchWrapper86_f13063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 3) = a (.wire 81 71) * a (.virt 16231) := by
  have c41583 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41584 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41585 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_0
  simp only [← c41583, ← c41584, ← c41585] at e_671_0
  have hr := e_671_0
  linear_combination hr

theorem publicBatchWrapper86_f13064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 7) = a (.wire 81 71) * a (.virt 16232) := by
  have c41586 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41587 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41588 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_1
  simp only [← c41586, ← c41587, ← c41588] at e_671_1
  have hr := e_671_1
  linear_combination hr

theorem publicBatchWrapper86_f13065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 11) = a (.wire 81 71) * a (.virt 16233) := by
  have c41589 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41590 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41591 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_2
  simp only [← c41589, ← c41590, ← c41591] at e_671_2
  have hr := e_671_2
  linear_combination hr

theorem publicBatchWrapper86_f13066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 15) = a (.wire 81 71) * a (.virt 16234) := by
  have c41592 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41593 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41594 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_3
  simp only [← c41592, ← c41593, ← c41594] at e_671_3
  have hr := e_671_3
  linear_combination hr

theorem publicBatchWrapper86_f13067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 19) = a (.wire 81 71) * a (.virt 16236) := by
  have c41595 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41596 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41597 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_4
  simp only [← c41595, ← c41596, ← c41597] at e_671_4
  have hr := e_671_4
  linear_combination hr

theorem publicBatchWrapper86_f13068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 23) = a (.wire 81 71) * a (.virt 16237) := by
  have c41598 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41599 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41600 := (publicBatchWrapper86_copies1300 a h).1
  have e_671_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_5
  simp only [← c41598, ← c41599, ← c41600] at e_671_5
  have hr := e_671_5
  linear_combination hr

theorem publicBatchWrapper86_f13069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 27) = a (.wire 81 71) * a (.virt 16238) := by
  have c41601 := (publicBatchWrapper86_copies1300 a h).2.1
  have c41602 := (publicBatchWrapper86_copies1300 a h).2.2.1
  have c41603 := (publicBatchWrapper86_copies1300 a h).2.2.2.1
  have e_671_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_6
  simp only [← c41601, ← c41602, ← c41603] at e_671_6
  have hr := e_671_6
  linear_combination hr

theorem publicBatchWrapper86_f13070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 31) = a (.wire 81 71) * a (.virt 16239) := by
  have c41604 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.1
  have c41605 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.1
  have c41606 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.1
  have e_671_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_7
  simp only [← c41604, ← c41605, ← c41606] at e_671_7
  have hr := e_671_7
  linear_combination hr

theorem publicBatchWrapper86_f13071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 35) = a (.wire 81 71) * a (.virt 16241) := by
  have c41607 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.1
  have c41608 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.1
  have c41609 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.1
  have e_671_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_8
  simp only [← c41607, ← c41608, ← c41609] at e_671_8
  have hr := e_671_8
  linear_combination hr

theorem publicBatchWrapper86_f13072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 39) = a (.wire 81 71) * a (.virt 16242) := by
  have c41610 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41611 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41612 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_9
  simp only [← c41610, ← c41611, ← c41612] at e_671_9
  have hr := e_671_9
  linear_combination hr

theorem publicBatchWrapper86_f13073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 43) = a (.wire 81 71) * a (.virt 16243) := by
  have c41613 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41614 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41615 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_10
  simp only [← c41613, ← c41614, ← c41615] at e_671_10
  have hr := e_671_10
  linear_combination hr

theorem publicBatchWrapper86_f13074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 47) = a (.wire 81 71) * a (.virt 16244) := by
  have c41616 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41617 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41618 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_11
  simp only [← c41616, ← c41617, ← c41618] at e_671_11
  have hr := e_671_11
  linear_combination hr

theorem publicBatchWrapper86_f13075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 51) = a (.wire 81 71) * a (.virt 16246) := by
  have c41619 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41620 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41621 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_12
  simp only [← c41619, ← c41620, ← c41621] at e_671_12
  have hr := e_671_12
  linear_combination hr

theorem publicBatchWrapper86_f13076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 55) = a (.wire 81 71) * a (.virt 16247) := by
  have c41622 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41623 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41624 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_13
  simp only [← c41622, ← c41623, ← c41624] at e_671_13
  have hr := e_671_13
  linear_combination hr

theorem publicBatchWrapper86_f13077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 59) = a (.wire 81 71) * a (.virt 16248) := by
  have c41625 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41626 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41627 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_14
  simp only [← c41625, ← c41626, ← c41627] at e_671_14
  have hr := e_671_14
  linear_combination hr

theorem publicBatchWrapper86_f13078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 63) = a (.wire 81 71) * a (.virt 16249) := by
  have c41628 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41629 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41630 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_15
  simp only [← c41628, ← c41629, ← c41630] at e_671_15
  have hr := e_671_15
  linear_combination hr

theorem publicBatchWrapper86_f13079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 67) = a (.wire 81 71) * a (.virt 16251) := by
  have c41631 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41632 := (publicBatchWrapper86_copies1301 a h).1
  have c41633 := (publicBatchWrapper86_copies1301 a h).2.1
  have e_671_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_16
  simp only [← c41631, ← c41632, ← c41633] at e_671_16
  have hr := e_671_16
  linear_combination hr

theorem publicBatchWrapper86_f13080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 71) = a (.wire 81 71) * a (.virt 16252) := by
  have c41634 := (publicBatchWrapper86_copies1301 a h).2.2.1
  have c41635 := (publicBatchWrapper86_copies1301 a h).2.2.2.1
  have c41636 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.1
  have e_671_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_17
  simp only [← c41634, ← c41635, ← c41636] at e_671_17
  have hr := e_671_17
  linear_combination hr

theorem publicBatchWrapper86_f13081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 75) = a (.wire 81 71) * a (.virt 16253) := by
  have c41637 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.1
  have c41638 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.1
  have c41639 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.1
  have e_671_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_18
  simp only [← c41637, ← c41638, ← c41639] at e_671_18
  have hr := e_671_18
  linear_combination hr

theorem publicBatchWrapper86_f13082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 79) = a (.wire 81 71) * a (.virt 16254) := by
  have c41640 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.1
  have c41641 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.1
  have c41642 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_671_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_19
  simp only [← c41640, ← c41641, ← c41642] at e_671_19
  have hr := e_671_19
  linear_combination hr

theorem publicBatchWrapper86_f13083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 3) = a (.wire 81 71) * a (.virt 16256) := by
  have c41643 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41644 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41645 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_0
  simp only [← c41643, ← c41644, ← c41645] at e_672_0
  have hr := e_672_0
  linear_combination hr

theorem publicBatchWrapper86_f13084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 7) = a (.wire 81 71) * a (.virt 16257) := by
  have c41646 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41647 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41648 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_1
  simp only [← c41646, ← c41647, ← c41648] at e_672_1
  have hr := e_672_1
  linear_combination hr

theorem publicBatchWrapper86_f13085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 11) = a (.wire 81 71) * a (.virt 16258) := by
  have c41649 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41650 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41651 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_2
  simp only [← c41649, ← c41650, ← c41651] at e_672_2
  have hr := e_672_2
  linear_combination hr

theorem publicBatchWrapper86_f13086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 15) = a (.wire 81 71) * a (.virt 16259) := by
  have c41652 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41653 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41654 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_3
  simp only [← c41652, ← c41653, ← c41654] at e_672_3
  have hr := e_672_3
  linear_combination hr

theorem publicBatchWrapper86_f13087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 19) = a (.wire 81 71) * a (.virt 16261) := by
  have c41655 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41656 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41657 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_4
  simp only [← c41655, ← c41656, ← c41657] at e_672_4
  have hr := e_672_4
  linear_combination hr

theorem publicBatchWrapper86_f13088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 23) = a (.wire 81 71) * a (.virt 16262) := by
  have c41658 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41659 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41660 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_5
  simp only [← c41658, ← c41659, ← c41660] at e_672_5
  have hr := e_672_5
  linear_combination hr

theorem publicBatchWrapper86_f13089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 27) = a (.wire 81 71) * a (.virt 16263) := by
  have c41661 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41662 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41663 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_672_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_6
  simp only [← c41661, ← c41662, ← c41663] at e_672_6
  have hr := e_672_6
  linear_combination hr

theorem publicBatchWrapper86_f13090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 31) = a (.wire 81 71) * a (.virt 16264) := by
  have c41664 := (publicBatchWrapper86_copies1302 a h).1
  have c41665 := (publicBatchWrapper86_copies1302 a h).2.1
  have c41666 := (publicBatchWrapper86_copies1302 a h).2.2.1
  have e_672_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_7
  simp only [← c41664, ← c41665, ← c41666] at e_672_7
  have hr := e_672_7
  linear_combination hr

theorem publicBatchWrapper86_f13091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 35) = a (.wire 81 71) * a (.virt 16266) := by
  have c41667 := (publicBatchWrapper86_copies1302 a h).2.2.2.1
  have c41668 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.1
  have c41669 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.1
  have e_672_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_8
  simp only [← c41667, ← c41668, ← c41669] at e_672_8
  have hr := e_672_8
  linear_combination hr

theorem publicBatchWrapper86_f13092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 39) = a (.wire 81 71) * a (.virt 16267) := by
  have c41670 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.1
  have c41671 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.1
  have c41672 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.1
  have e_672_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_9
  simp only [← c41670, ← c41671, ← c41672] at e_672_9
  have hr := e_672_9
  linear_combination hr

theorem publicBatchWrapper86_f13093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 43) = a (.wire 81 71) * a (.virt 16268) := by
  have c41673 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.1
  have c41674 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41675 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_10
  simp only [← c41673, ← c41674, ← c41675] at e_672_10
  have hr := e_672_10
  linear_combination hr

theorem publicBatchWrapper86_f13094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 47) = a (.wire 81 71) * a (.virt 16269) := by
  have c41676 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41677 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41678 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_11
  simp only [← c41676, ← c41677, ← c41678] at e_672_11
  have hr := e_672_11
  linear_combination hr

theorem publicBatchWrapper86_f13095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 51) = a (.wire 81 71) * a (.virt 16271) := by
  have c41679 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41680 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41681 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_12
  simp only [← c41679, ← c41680, ← c41681] at e_672_12
  have hr := e_672_12
  linear_combination hr

theorem publicBatchWrapper86_f13096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 55) = a (.wire 81 71) * a (.virt 16272) := by
  have c41682 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41683 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41684 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_13
  simp only [← c41682, ← c41683, ← c41684] at e_672_13
  have hr := e_672_13
  linear_combination hr

theorem publicBatchWrapper86_f13097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 59) = a (.wire 81 71) * a (.virt 16273) := by
  have c41685 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41686 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41687 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_14
  simp only [← c41685, ← c41686, ← c41687] at e_672_14
  have hr := e_672_14
  linear_combination hr

theorem publicBatchWrapper86_f13098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 63) = a (.wire 81 71) * a (.virt 16274) := by
  have c41688 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41689 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41690 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_15
  simp only [← c41688, ← c41689, ← c41690] at e_672_15
  have hr := e_672_15
  linear_combination hr

theorem publicBatchWrapper86_f13099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 67) = a (.wire 81 71) * a (.virt 16276) := by
  have c41691 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41692 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41693 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_16
  simp only [← c41691, ← c41692, ← c41693] at e_672_16
  have hr := e_672_16
  linear_combination hr

theorem publicBatchWrapper86_f13100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 71) = a (.wire 81 71) * a (.virt 16277) := by
  have c41694 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41695 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41696 := (publicBatchWrapper86_copies1303 a h).1
  have e_672_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_17
  simp only [← c41694, ← c41695, ← c41696] at e_672_17
  have hr := e_672_17
  linear_combination hr

theorem publicBatchWrapper86_f13101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 75) = a (.wire 81 71) * a (.virt 16278) := by
  have c41697 := (publicBatchWrapper86_copies1303 a h).2.1
  have c41698 := (publicBatchWrapper86_copies1303 a h).2.2.1
  have c41699 := (publicBatchWrapper86_copies1303 a h).2.2.2.1
  have e_672_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_18
  simp only [← c41697, ← c41698, ← c41699] at e_672_18
  have hr := e_672_18
  linear_combination hr

theorem publicBatchWrapper86_f13102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 79) = a (.wire 81 71) * a (.virt 16279) := by
  have c41700 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.1
  have c41701 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.1
  have c41702 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.1
  have e_672_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_19
  simp only [← c41700, ← c41701, ← c41702] at e_672_19
  have hr := e_672_19
  linear_combination hr

theorem publicBatchWrapper86_f13103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 3) = a (.wire 81 71) * a (.virt 16281) := by
  have c41703 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.1
  have c41704 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.1
  have c41705 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.1
  have e_673_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_0
  simp only [← c41703, ← c41704, ← c41705] at e_673_0
  have hr := e_673_0
  linear_combination hr

theorem publicBatchWrapper86_f13104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 7) = a (.wire 81 71) * a (.virt 16282) := by
  have c41706 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41707 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41708 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_1
  simp only [← c41706, ← c41707, ← c41708] at e_673_1
  have hr := e_673_1
  linear_combination hr

theorem publicBatchWrapper86_f13105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 11) = a (.wire 81 71) * a (.virt 16283) := by
  have c41709 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41710 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41711 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_2
  simp only [← c41709, ← c41710, ← c41711] at e_673_2
  have hr := e_673_2
  linear_combination hr

theorem publicBatchWrapper86_f13106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 15) = a (.wire 81 71) * a (.virt 16284) := by
  have c41712 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41713 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41714 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_3
  simp only [← c41712, ← c41713, ← c41714] at e_673_3
  have hr := e_673_3
  linear_combination hr

theorem publicBatchWrapper86_f13107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 19) = a (.wire 81 71) * a (.virt 16286) := by
  have c41715 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41716 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41717 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_4
  simp only [← c41715, ← c41716, ← c41717] at e_673_4
  have hr := e_673_4
  linear_combination hr

theorem publicBatchWrapper86_f13108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 23) = a (.wire 81 71) * a (.virt 16287) := by
  have c41718 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41719 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41720 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_5
  simp only [← c41718, ← c41719, ← c41720] at e_673_5
  have hr := e_673_5
  linear_combination hr

theorem publicBatchWrapper86_f13109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 27) = a (.wire 81 71) * a (.virt 16288) := by
  have c41721 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41722 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41723 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_6
  simp only [← c41721, ← c41722, ← c41723] at e_673_6
  have hr := e_673_6
  linear_combination hr

theorem publicBatchWrapper86_f13110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 31) = a (.wire 81 71) * a (.virt 16289) := by
  have c41724 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41725 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41726 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_7
  simp only [← c41724, ← c41725, ← c41726] at e_673_7
  have hr := e_673_7
  linear_combination hr

theorem publicBatchWrapper86_f13111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 35) = a (.wire 81 71) * a (.virt 16291) := by
  have c41727 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41728 := (publicBatchWrapper86_copies1304 a h).1
  have c41729 := (publicBatchWrapper86_copies1304 a h).2.1
  have e_673_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_8
  simp only [← c41727, ← c41728, ← c41729] at e_673_8
  have hr := e_673_8
  linear_combination hr

theorem publicBatchWrapper86_f13112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 39) = a (.wire 81 71) * a (.virt 16292) := by
  have c41730 := (publicBatchWrapper86_copies1304 a h).2.2.1
  have c41731 := (publicBatchWrapper86_copies1304 a h).2.2.2.1
  have c41732 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.1
  have e_673_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_9
  simp only [← c41730, ← c41731, ← c41732] at e_673_9
  have hr := e_673_9
  linear_combination hr

theorem publicBatchWrapper86_f13113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 43) = a (.wire 81 71) * a (.virt 16293) := by
  have c41733 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.1
  have c41734 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.1
  have c41735 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.1
  have e_673_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_10
  simp only [← c41733, ← c41734, ← c41735] at e_673_10
  have hr := e_673_10
  linear_combination hr

theorem publicBatchWrapper86_f13114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 47) = a (.wire 81 71) * a (.virt 16294) := by
  have c41736 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.1
  have c41737 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.1
  have c41738 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_673_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_11
  simp only [← c41736, ← c41737, ← c41738] at e_673_11
  have hr := e_673_11
  linear_combination hr

theorem publicBatchWrapper86_f13115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 51) = a (.wire 81 71) * a (.virt 16296) := by
  have c41739 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41740 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41741 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_12
  simp only [← c41739, ← c41740, ← c41741] at e_673_12
  have hr := e_673_12
  linear_combination hr

theorem publicBatchWrapper86_f13116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 55) = a (.wire 81 71) * a (.virt 16297) := by
  have c41742 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41743 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41744 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_13
  simp only [← c41742, ← c41743, ← c41744] at e_673_13
  have hr := e_673_13
  linear_combination hr

theorem publicBatchWrapper86_f13117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 59) = a (.wire 81 71) * a (.virt 16298) := by
  have c41745 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41746 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41747 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_14
  simp only [← c41745, ← c41746, ← c41747] at e_673_14
  have hr := e_673_14
  linear_combination hr

theorem publicBatchWrapper86_f13118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 63) = a (.wire 81 71) * a (.virt 16299) := by
  have c41748 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41749 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41750 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_15
  simp only [← c41748, ← c41749, ← c41750] at e_673_15
  have hr := e_673_15
  linear_combination hr

theorem publicBatchWrapper86_f13119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 67) = a (.wire 81 71) * a (.virt 16301) := by
  have c41751 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41752 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41753 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_16
  simp only [← c41751, ← c41752, ← c41753] at e_673_16
  have hr := e_673_16
  linear_combination hr

theorem publicBatchWrapper86_f13120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 71) = a (.wire 81 71) * a (.virt 16302) := by
  have c41754 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41755 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41756 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_17
  simp only [← c41754, ← c41755, ← c41756] at e_673_17
  have hr := e_673_17
  linear_combination hr

theorem publicBatchWrapper86_f13121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 75) = a (.wire 81 71) * a (.virt 16303) := by
  have c41757 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41758 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41759 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_673_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_18
  simp only [← c41757, ← c41758, ← c41759] at e_673_18
  have hr := e_673_18
  linear_combination hr

theorem publicBatchWrapper86_f13122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 79) = a (.wire 81 71) * a (.virt 16304) := by
  have c41760 := (publicBatchWrapper86_copies1305 a h).1
  have c41761 := (publicBatchWrapper86_copies1305 a h).2.1
  have c41762 := (publicBatchWrapper86_copies1305 a h).2.2.1
  have e_673_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_19
  simp only [← c41760, ← c41761, ← c41762] at e_673_19
  have hr := e_673_19
  linear_combination hr

theorem publicBatchWrapper86_f13123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 3) = a (.wire 81 71) * a (.virt 16306) := by
  have c41763 := (publicBatchWrapper86_copies1305 a h).2.2.2.1
  have c41764 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.1
  have c41765 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.1
  have e_674_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_0
  simp only [← c41763, ← c41764, ← c41765] at e_674_0
  have hr := e_674_0
  linear_combination hr

theorem publicBatchWrapper86_f13124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 7) = a (.wire 81 71) * a (.virt 16307) := by
  have c41766 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.1
  have c41767 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.1
  have c41768 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.1
  have e_674_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_1
  simp only [← c41766, ← c41767, ← c41768] at e_674_1
  have hr := e_674_1
  linear_combination hr

theorem publicBatchWrapper86_f13125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 11) = a (.wire 81 71) * a (.virt 16308) := by
  have c41769 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.1
  have c41770 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41771 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_2
  simp only [← c41769, ← c41770, ← c41771] at e_674_2
  have hr := e_674_2
  linear_combination hr

theorem publicBatchWrapper86_f13126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 15) = a (.wire 81 71) * a (.virt 16309) := by
  have c41772 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41773 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41774 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_3
  simp only [← c41772, ← c41773, ← c41774] at e_674_3
  have hr := e_674_3
  linear_combination hr

theorem publicBatchWrapper86_f13127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 19) = a (.wire 81 71) * a (.virt 16311) := by
  have c41775 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41776 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41777 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_4
  simp only [← c41775, ← c41776, ← c41777] at e_674_4
  have hr := e_674_4
  linear_combination hr

theorem publicBatchWrapper86_f13128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 23) = a (.wire 81 71) * a (.virt 16312) := by
  have c41778 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41779 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41780 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_5
  simp only [← c41778, ← c41779, ← c41780] at e_674_5
  have hr := e_674_5
  linear_combination hr

theorem publicBatchWrapper86_f13129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 27) = a (.wire 81 71) * a (.virt 16313) := by
  have c41781 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41782 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41783 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_6
  simp only [← c41781, ← c41782, ← c41783] at e_674_6
  have hr := e_674_6
  linear_combination hr

theorem publicBatchWrapper86_f13130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 31) = a (.wire 81 71) * a (.virt 16314) := by
  have c41784 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41785 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41786 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_7
  simp only [← c41784, ← c41785, ← c41786] at e_674_7
  have hr := e_674_7
  linear_combination hr

theorem publicBatchWrapper86_f13131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 35) = a (.wire 81 71) * a (.virt 16316) := by
  have c41787 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41788 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41789 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_8
  simp only [← c41787, ← c41788, ← c41789] at e_674_8
  have hr := e_674_8
  linear_combination hr

theorem publicBatchWrapper86_f13132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 39) = a (.wire 81 71) * a (.virt 16317) := by
  have c41790 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41791 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41792 := (publicBatchWrapper86_copies1306 a h).1
  have e_674_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_9
  simp only [← c41790, ← c41791, ← c41792] at e_674_9
  have hr := e_674_9
  linear_combination hr

theorem publicBatchWrapper86_f13133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 43) = a (.wire 81 71) * a (.virt 16318) := by
  have c41793 := (publicBatchWrapper86_copies1306 a h).2.1
  have c41794 := (publicBatchWrapper86_copies1306 a h).2.2.1
  have c41795 := (publicBatchWrapper86_copies1306 a h).2.2.2.1
  have e_674_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_10
  simp only [← c41793, ← c41794, ← c41795] at e_674_10
  have hr := e_674_10
  linear_combination hr

theorem publicBatchWrapper86_f13134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 47) = a (.wire 81 71) * a (.virt 16319) := by
  have c41796 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.1
  have c41797 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.1
  have c41798 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.1
  have e_674_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_11
  simp only [← c41796, ← c41797, ← c41798] at e_674_11
  have hr := e_674_11
  linear_combination hr

theorem publicBatchWrapper86_f13135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 51) = a (.wire 81 71) * a (.virt 16321) := by
  have c41799 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.1
  have c41800 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.1
  have c41801 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.1
  have e_674_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_12
  simp only [← c41799, ← c41800, ← c41801] at e_674_12
  have hr := e_674_12
  linear_combination hr

theorem publicBatchWrapper86_f13136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 55) = a (.wire 81 71) * a (.virt 16322) := by
  have c41802 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41803 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41804 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_13
  simp only [← c41802, ← c41803, ← c41804] at e_674_13
  have hr := e_674_13
  linear_combination hr

theorem publicBatchWrapper86_f13137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 59) = a (.wire 81 71) * a (.virt 16323) := by
  have c41805 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41806 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41807 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_14
  simp only [← c41805, ← c41806, ← c41807] at e_674_14
  have hr := e_674_14
  linear_combination hr

theorem publicBatchWrapper86_f13138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 63) = a (.wire 81 71) * a (.virt 16324) := by
  have c41808 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41809 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41810 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_15
  simp only [← c41808, ← c41809, ← c41810] at e_674_15
  have hr := e_674_15
  linear_combination hr

theorem publicBatchWrapper86_f13139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 67) = a (.wire 81 71) * a (.virt 16326) := by
  have c41811 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41812 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41813 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_16
  simp only [← c41811, ← c41812, ← c41813] at e_674_16
  have hr := e_674_16
  linear_combination hr

theorem publicBatchWrapper86_f13140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 71) = a (.wire 81 71) * a (.virt 16327) := by
  have c41814 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41815 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41816 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_17
  simp only [← c41814, ← c41815, ← c41816] at e_674_17
  have hr := e_674_17
  linear_combination hr

theorem publicBatchWrapper86_f13141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 75) = a (.wire 81 71) * a (.virt 16328) := by
  have c41817 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41818 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41819 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_18
  simp only [← c41817, ← c41818, ← c41819] at e_674_18
  have hr := e_674_18
  linear_combination hr

theorem publicBatchWrapper86_f13142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 79) = a (.wire 81 71) * a (.virt 16329) := by
  have c41820 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41821 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41822 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_19
  simp only [← c41820, ← c41821, ← c41822] at e_674_19
  have hr := e_674_19
  linear_combination hr

theorem publicBatchWrapper86_f13143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 3) = a (.wire 81 71) * a (.virt 16331) := by
  have c41823 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41824 := (publicBatchWrapper86_copies1307 a h).1
  have c41825 := (publicBatchWrapper86_copies1307 a h).2.1
  have e_675_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_0
  simp only [← c41823, ← c41824, ← c41825] at e_675_0
  have hr := e_675_0
  linear_combination hr

theorem publicBatchWrapper86_f13144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 7) = a (.wire 81 71) * a (.virt 16332) := by
  have c41826 := (publicBatchWrapper86_copies1307 a h).2.2.1
  have c41827 := (publicBatchWrapper86_copies1307 a h).2.2.2.1
  have c41828 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.1
  have e_675_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_1
  simp only [← c41826, ← c41827, ← c41828] at e_675_1
  have hr := e_675_1
  linear_combination hr

theorem publicBatchWrapper86_f13145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 11) = a (.wire 81 71) * a (.virt 16333) := by
  have c41829 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.1
  have c41830 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.1
  have c41831 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.1
  have e_675_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_2
  simp only [← c41829, ← c41830, ← c41831] at e_675_2
  have hr := e_675_2
  linear_combination hr

theorem publicBatchWrapper86_f13146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 15) = a (.wire 81 71) * a (.virt 16334) := by
  have c41832 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.1
  have c41833 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.1
  have c41834 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_675_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_3
  simp only [← c41832, ← c41833, ← c41834] at e_675_3
  have hr := e_675_3
  linear_combination hr

theorem publicBatchWrapper86_f13147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 19) = a (.wire 81 71) * a (.virt 16336) := by
  have c41835 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41836 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41837 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_4
  simp only [← c41835, ← c41836, ← c41837] at e_675_4
  have hr := e_675_4
  linear_combination hr

theorem publicBatchWrapper86_f13148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 23) = a (.wire 81 71) * a (.virt 16337) := by
  have c41838 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41839 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41840 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_5
  simp only [← c41838, ← c41839, ← c41840] at e_675_5
  have hr := e_675_5
  linear_combination hr

theorem publicBatchWrapper86_f13149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 27) = a (.wire 81 71) * a (.virt 16338) := by
  have c41841 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41842 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41843 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_6
  simp only [← c41841, ← c41842, ← c41843] at e_675_6
  have hr := e_675_6
  linear_combination hr

theorem publicBatchWrapper86_f13150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 31) = a (.wire 81 71) * a (.virt 16339) := by
  have c41844 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41845 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41846 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_7
  simp only [← c41844, ← c41845, ← c41846] at e_675_7
  have hr := e_675_7
  linear_combination hr

theorem publicBatchWrapper86_f13151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 35) = a (.wire 81 71) * a (.virt 16341) := by
  have c41847 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41848 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41849 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_8
  simp only [← c41847, ← c41848, ← c41849] at e_675_8
  have hr := e_675_8
  linear_combination hr

theorem publicBatchWrapper86_f13152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 39) = a (.wire 81 71) * a (.virt 16342) := by
  have c41850 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41851 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41852 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_9
  simp only [← c41850, ← c41851, ← c41852] at e_675_9
  have hr := e_675_9
  linear_combination hr

theorem publicBatchWrapper86_f13153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 43) = a (.wire 81 71) * a (.virt 16343) := by
  have c41853 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41854 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41855 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_675_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_10
  simp only [← c41853, ← c41854, ← c41855] at e_675_10
  have hr := e_675_10
  linear_combination hr

theorem publicBatchWrapper86_f13154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 47) = a (.wire 81 71) * a (.virt 16344) := by
  have c41856 := (publicBatchWrapper86_copies1308 a h).1
  have c41857 := (publicBatchWrapper86_copies1308 a h).2.1
  have c41858 := (publicBatchWrapper86_copies1308 a h).2.2.1
  have e_675_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_11
  simp only [← c41856, ← c41857, ← c41858] at e_675_11
  have hr := e_675_11
  linear_combination hr

theorem publicBatchWrapper86_f13155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 51) = a (.wire 81 71) * a (.virt 16346) := by
  have c41859 := (publicBatchWrapper86_copies1308 a h).2.2.2.1
  have c41860 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.1
  have c41861 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.1
  have e_675_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_12
  simp only [← c41859, ← c41860, ← c41861] at e_675_12
  have hr := e_675_12
  linear_combination hr

theorem publicBatchWrapper86_f13156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 55) = a (.wire 81 71) * a (.virt 16347) := by
  have c41862 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.1
  have c41863 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.1
  have c41864 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.1
  have e_675_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_13
  simp only [← c41862, ← c41863, ← c41864] at e_675_13
  have hr := e_675_13
  linear_combination hr

theorem publicBatchWrapper86_f13157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 59) = a (.wire 81 71) * a (.virt 16348) := by
  have c41865 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.1
  have c41866 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41867 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_14
  simp only [← c41865, ← c41866, ← c41867] at e_675_14
  have hr := e_675_14
  linear_combination hr

theorem publicBatchWrapper86_f13158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 63) = a (.wire 81 71) * a (.virt 16349) := by
  have c41868 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41869 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41870 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_15
  simp only [← c41868, ← c41869, ← c41870] at e_675_15
  have hr := e_675_15
  linear_combination hr

theorem publicBatchWrapper86_f13159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 67) = a (.wire 81 71) * a (.virt 16351) := by
  have c41871 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41872 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41873 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_16
  simp only [← c41871, ← c41872, ← c41873] at e_675_16
  have hr := e_675_16
  linear_combination hr

theorem publicBatchWrapper86_f13160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 71) = a (.wire 81 71) * a (.virt 16352) := by
  have c41874 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41875 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41876 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_17
  simp only [← c41874, ← c41875, ← c41876] at e_675_17
  have hr := e_675_17
  linear_combination hr

theorem publicBatchWrapper86_f13161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 75) = a (.wire 81 71) * a (.virt 16353) := by
  have c41877 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41878 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41879 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_18
  simp only [← c41877, ← c41878, ← c41879] at e_675_18
  have hr := e_675_18
  linear_combination hr

theorem publicBatchWrapper86_f13162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 79) = a (.wire 81 71) * a (.virt 16354) := by
  have c41880 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41881 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41882 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_19
  simp only [← c41880, ← c41881, ← c41882] at e_675_19
  have hr := e_675_19
  linear_combination hr

theorem publicBatchWrapper86_f13163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 3) = a (.wire 81 71) * a (.virt 16356) := by
  have c41883 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41884 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41885 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_0
  simp only [← c41883, ← c41884, ← c41885] at e_676_0
  have hr := e_676_0
  linear_combination hr

theorem publicBatchWrapper86_f13164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 7) = a (.wire 81 71) * a (.virt 16357) := by
  have c41886 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41887 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41888 := (publicBatchWrapper86_copies1309 a h).1
  have e_676_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_1
  simp only [← c41886, ← c41887, ← c41888] at e_676_1
  have hr := e_676_1
  linear_combination hr

theorem publicBatchWrapper86_f13165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 11) = a (.wire 81 71) * a (.virt 16358) := by
  have c41889 := (publicBatchWrapper86_copies1309 a h).2.1
  have c41890 := (publicBatchWrapper86_copies1309 a h).2.2.1
  have c41891 := (publicBatchWrapper86_copies1309 a h).2.2.2.1
  have e_676_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_2
  simp only [← c41889, ← c41890, ← c41891] at e_676_2
  have hr := e_676_2
  linear_combination hr

theorem publicBatchWrapper86_f13166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 15) = a (.wire 81 71) * a (.virt 16359) := by
  have c41892 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.1
  have c41893 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.1
  have c41894 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.1
  have e_676_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_3
  simp only [← c41892, ← c41893, ← c41894] at e_676_3
  have hr := e_676_3
  linear_combination hr

theorem publicBatchWrapper86_f13167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 19) = a (.wire 81 71) * a (.virt 16361) := by
  have c41895 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.1
  have c41896 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.1
  have c41897 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.1
  have e_676_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_4
  simp only [← c41895, ← c41896, ← c41897] at e_676_4
  have hr := e_676_4
  linear_combination hr

theorem publicBatchWrapper86_f13168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 23) = a (.wire 81 71) * a (.virt 16362) := by
  have c41898 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41899 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41900 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_5
  simp only [← c41898, ← c41899, ← c41900] at e_676_5
  have hr := e_676_5
  linear_combination hr

theorem publicBatchWrapper86_f13169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 27) = a (.wire 81 71) * a (.virt 16363) := by
  have c41901 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41902 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41903 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_6
  simp only [← c41901, ← c41902, ← c41903] at e_676_6
  have hr := e_676_6
  linear_combination hr

theorem publicBatchWrapper86_f13170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 31) = a (.wire 81 71) * a (.virt 16364) := by
  have c41904 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41905 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41906 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_7
  simp only [← c41904, ← c41905, ← c41906] at e_676_7
  have hr := e_676_7
  linear_combination hr

theorem publicBatchWrapper86_f13171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 35) = a (.wire 81 71) * a (.virt 16366) := by
  have c41907 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41908 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41909 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_8
  simp only [← c41907, ← c41908, ← c41909] at e_676_8
  have hr := e_676_8
  linear_combination hr

theorem publicBatchWrapper86_f13172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 39) = a (.wire 81 71) * a (.virt 16367) := by
  have c41910 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41911 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41912 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_9
  simp only [← c41910, ← c41911, ← c41912] at e_676_9
  have hr := e_676_9
  linear_combination hr

theorem publicBatchWrapper86_f13173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 43) = a (.wire 81 71) * a (.virt 16368) := by
  have c41913 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41914 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41915 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_10
  simp only [← c41913, ← c41914, ← c41915] at e_676_10
  have hr := e_676_10
  linear_combination hr

theorem publicBatchWrapper86_f13174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 47) = a (.wire 81 71) * a (.virt 16369) := by
  have c41916 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41917 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41918 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_11
  simp only [← c41916, ← c41917, ← c41918] at e_676_11
  have hr := e_676_11
  linear_combination hr

theorem publicBatchWrapper86_f13175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 51) = a (.wire 83 27) * a (.virt 16411) := by
  have c41919 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41920 := (publicBatchWrapper86_copies1310 a h).1
  have c41921 := (publicBatchWrapper86_copies1310 a h).2.1
  have e_676_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_12
  simp only [← c41919, ← c41920, ← c41921] at e_676_12
  have hr := e_676_12
  linear_combination hr

theorem publicBatchWrapper86_f13176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 55) = a (.wire 83 27) * a (.virt 16412) := by
  have c41922 := (publicBatchWrapper86_copies1310 a h).2.2.1
  have c41923 := (publicBatchWrapper86_copies1310 a h).2.2.2.1
  have c41924 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.1
  have e_676_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_13
  simp only [← c41922, ← c41923, ← c41924] at e_676_13
  have hr := e_676_13
  linear_combination hr

theorem publicBatchWrapper86_f13177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 59) = a (.wire 83 27) * a (.virt 16413) := by
  have c41925 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.1
  have c41926 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.1
  have c41927 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.1
  have e_676_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_14
  simp only [← c41925, ← c41926, ← c41927] at e_676_14
  have hr := e_676_14
  linear_combination hr

theorem publicBatchWrapper86_f13178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 63) = a (.wire 83 27) * a (.virt 16414) := by
  have c41928 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.1
  have c41929 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.1
  have c41930 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_676_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_15
  simp only [← c41928, ← c41929, ← c41930] at e_676_15
  have hr := e_676_15
  linear_combination hr

theorem publicBatchWrapper86_f13179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 67) = a (.wire 83 27) * a (.virt 16416) := by
  have c41931 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41932 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41933 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_16
  simp only [← c41931, ← c41932, ← c41933] at e_676_16
  have hr := e_676_16
  linear_combination hr

theorem publicBatchWrapper86_f13180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 71) = a (.wire 83 27) * a (.virt 16417) := by
  have c41934 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41935 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41936 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_17
  simp only [← c41934, ← c41935, ← c41936] at e_676_17
  have hr := e_676_17
  linear_combination hr

theorem publicBatchWrapper86_f13181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 75) = a (.wire 83 27) * a (.virt 16418) := by
  have c41937 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41938 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41939 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_18
  simp only [← c41937, ← c41938, ← c41939] at e_676_18
  have hr := e_676_18
  linear_combination hr

theorem publicBatchWrapper86_f13182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 79) = a (.wire 83 27) * a (.virt 16419) := by
  have c41940 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41941 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41942 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_19
  simp only [← c41940, ← c41941, ← c41942] at e_676_19
  have hr := e_676_19
  linear_combination hr

theorem publicBatchWrapper86_f13183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 3) = a (.wire 83 27) * a (.virt 16421) := by
  have c41943 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41944 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41945 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_0
  simp only [← c41943, ← c41944, ← c41945] at e_677_0
  have hr := e_677_0
  linear_combination hr

theorem publicBatchWrapper86_f13184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 7) = a (.wire 83 27) * a (.virt 16422) := by
  have c41946 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41947 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41948 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_1
  simp only [← c41946, ← c41947, ← c41948] at e_677_1
  have hr := e_677_1
  linear_combination hr

theorem publicBatchWrapper86_f13185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 11) = a (.wire 83 27) * a (.virt 16423) := by
  have c41949 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41950 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41951 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_677_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_2
  simp only [← c41949, ← c41950, ← c41951] at e_677_2
  have hr := e_677_2
  linear_combination hr

theorem publicBatchWrapper86_f13186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 15) = a (.wire 83 27) * a (.virt 16424) := by
  have c41952 := (publicBatchWrapper86_copies1311 a h).1
  have c41953 := (publicBatchWrapper86_copies1311 a h).2.1
  have c41954 := (publicBatchWrapper86_copies1311 a h).2.2.1
  have e_677_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_3
  simp only [← c41952, ← c41953, ← c41954] at e_677_3
  have hr := e_677_3
  linear_combination hr

theorem publicBatchWrapper86_f13187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 19) = a (.wire 83 27) * a (.virt 16426) := by
  have c41955 := (publicBatchWrapper86_copies1311 a h).2.2.2.1
  have c41956 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.1
  have c41957 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.1
  have e_677_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_4
  simp only [← c41955, ← c41956, ← c41957] at e_677_4
  have hr := e_677_4
  linear_combination hr

theorem publicBatchWrapper86_f13188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 23) = a (.wire 83 27) * a (.virt 16427) := by
  have c41958 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.1
  have c41959 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.1
  have c41960 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.1
  have e_677_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_5
  simp only [← c41958, ← c41959, ← c41960] at e_677_5
  have hr := e_677_5
  linear_combination hr

theorem publicBatchWrapper86_f13189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 27) = a (.wire 83 27) * a (.virt 16428) := by
  have c41961 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.1
  have c41962 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41963 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_6
  simp only [← c41961, ← c41962, ← c41963] at e_677_6
  have hr := e_677_6
  linear_combination hr

theorem publicBatchWrapper86_f13190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 31) = a (.wire 83 27) * a (.virt 16429) := by
  have c41964 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41965 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41966 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_7
  simp only [← c41964, ← c41965, ← c41966] at e_677_7
  have hr := e_677_7
  linear_combination hr

theorem publicBatchWrapper86_f13191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 35) = a (.wire 83 27) * a (.virt 16431) := by
  have c41967 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41968 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41969 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_8
  simp only [← c41967, ← c41968, ← c41969] at e_677_8
  have hr := e_677_8
  linear_combination hr

theorem publicBatchWrapper86_f13192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 39) = a (.wire 83 27) * a (.virt 16432) := by
  have c41970 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41971 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41972 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_9
  simp only [← c41970, ← c41971, ← c41972] at e_677_9
  have hr := e_677_9
  linear_combination hr

theorem publicBatchWrapper86_f13193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 43) = a (.wire 83 27) * a (.virt 16433) := by
  have c41973 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41974 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41975 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_10
  simp only [← c41973, ← c41974, ← c41975] at e_677_10
  have hr := e_677_10
  linear_combination hr

theorem publicBatchWrapper86_f13194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 47) = a (.wire 83 27) * a (.virt 16434) := by
  have c41976 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41977 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41978 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_11
  simp only [← c41976, ← c41977, ← c41978] at e_677_11
  have hr := e_677_11
  linear_combination hr

theorem publicBatchWrapper86_f13195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 51) = a (.wire 83 27) * a (.virt 16436) := by
  have c41979 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41980 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41981 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_12
  simp only [← c41979, ← c41980, ← c41981] at e_677_12
  have hr := e_677_12
  linear_combination hr

theorem publicBatchWrapper86_f13196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 55) = a (.wire 83 27) * a (.virt 16437) := by
  have c41982 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41983 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41984 := (publicBatchWrapper86_copies1312 a h).1
  have e_677_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_13
  simp only [← c41982, ← c41983, ← c41984] at e_677_13
  have hr := e_677_13
  linear_combination hr

theorem publicBatchWrapper86_f13197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 59) = a (.wire 83 27) * a (.virt 16438) := by
  have c41985 := (publicBatchWrapper86_copies1312 a h).2.1
  have c41986 := (publicBatchWrapper86_copies1312 a h).2.2.1
  have c41987 := (publicBatchWrapper86_copies1312 a h).2.2.2.1
  have e_677_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_14
  simp only [← c41985, ← c41986, ← c41987] at e_677_14
  have hr := e_677_14
  linear_combination hr

theorem publicBatchWrapper86_f13198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 63) = a (.wire 83 27) * a (.virt 16439) := by
  have c41988 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.1
  have c41989 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.1
  have c41990 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.1
  have e_677_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_15
  simp only [← c41988, ← c41989, ← c41990] at e_677_15
  have hr := e_677_15
  linear_combination hr

theorem publicBatchWrapper86_f13199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 67) = a (.wire 83 27) * a (.virt 16441) := by
  have c41991 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.1
  have c41992 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.1
  have c41993 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.1
  have e_677_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_16
  simp only [← c41991, ← c41992, ← c41993] at e_677_16
  have hr := e_677_16
  linear_combination hr

theorem publicBatchWrapper86_f13200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 71) = a (.wire 83 27) * a (.virt 16442) := by
  have c41994 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41995 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41996 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_17
  simp only [← c41994, ← c41995, ← c41996] at e_677_17
  have hr := e_677_17
  linear_combination hr

theorem publicBatchWrapper86_f13201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 75) = a (.wire 83 27) * a (.virt 16443) := by
  have c41997 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41998 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41999 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_18
  simp only [← c41997, ← c41998, ← c41999] at e_677_18
  have hr := e_677_18
  linear_combination hr

theorem publicBatchWrapper86_f13202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 79) = a (.wire 83 27) * a (.virt 16444) := by
  have c42000 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42001 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42002 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_19
  simp only [← c42000, ← c42001, ← c42002] at e_677_19
  have hr := e_677_19
  linear_combination hr

theorem publicBatchWrapper86_f13203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 3) = a (.wire 83 27) * a (.virt 16446) := by
  have c42003 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42004 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42005 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_0
  simp only [← c42003, ← c42004, ← c42005] at e_678_0
  have hr := e_678_0
  linear_combination hr

theorem publicBatchWrapper86_f13204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 7) = a (.wire 83 27) * a (.virt 16447) := by
  have c42006 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42007 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42008 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_1
  simp only [← c42006, ← c42007, ← c42008] at e_678_1
  have hr := e_678_1
  linear_combination hr

theorem publicBatchWrapper86_f13205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 11) = a (.wire 83 27) * a (.virt 16448) := by
  have c42009 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42010 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42011 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_2
  simp only [← c42009, ← c42010, ← c42011] at e_678_2
  have hr := e_678_2
  linear_combination hr

theorem publicBatchWrapper86_f13206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 15) = a (.wire 83 27) * a (.virt 16449) := by
  have c42012 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42013 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42014 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_3
  simp only [← c42012, ← c42013, ← c42014] at e_678_3
  have hr := e_678_3
  linear_combination hr

theorem publicBatchWrapper86_f13207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 19) = a (.wire 83 27) * a (.virt 16451) := by
  have c42015 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42016 := (publicBatchWrapper86_copies1313 a h).1
  have c42017 := (publicBatchWrapper86_copies1313 a h).2.1
  have e_678_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_4
  simp only [← c42015, ← c42016, ← c42017] at e_678_4
  have hr := e_678_4
  linear_combination hr

theorem publicBatchWrapper86_f13208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 23) = a (.wire 83 27) * a (.virt 16452) := by
  have c42018 := (publicBatchWrapper86_copies1313 a h).2.2.1
  have c42019 := (publicBatchWrapper86_copies1313 a h).2.2.2.1
  have c42020 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.1
  have e_678_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_5
  simp only [← c42018, ← c42019, ← c42020] at e_678_5
  have hr := e_678_5
  linear_combination hr

theorem publicBatchWrapper86_f13209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 27) = a (.wire 83 27) * a (.virt 16453) := by
  have c42021 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.1
  have c42022 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.1
  have c42023 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.1
  have e_678_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_6
  simp only [← c42021, ← c42022, ← c42023] at e_678_6
  have hr := e_678_6
  linear_combination hr

theorem publicBatchWrapper86_f13210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 31) = a (.wire 83 27) * a (.virt 16454) := by
  have c42024 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.1
  have c42025 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.1
  have c42026 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_678_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_7
  simp only [← c42024, ← c42025, ← c42026] at e_678_7
  have hr := e_678_7
  linear_combination hr

theorem publicBatchWrapper86_f13211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 35) = a (.wire 83 27) * a (.virt 16456) := by
  have c42027 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42028 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42029 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_8
  simp only [← c42027, ← c42028, ← c42029] at e_678_8
  have hr := e_678_8
  linear_combination hr

theorem publicBatchWrapper86_f13212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 39) = a (.wire 83 27) * a (.virt 16457) := by
  have c42030 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42031 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42032 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_9
  simp only [← c42030, ← c42031, ← c42032] at e_678_9
  have hr := e_678_9
  linear_combination hr

theorem publicBatchWrapper86_f13213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 43) = a (.wire 83 27) * a (.virt 16458) := by
  have c42033 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42034 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42035 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_10
  simp only [← c42033, ← c42034, ← c42035] at e_678_10
  have hr := e_678_10
  linear_combination hr

theorem publicBatchWrapper86_f13214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 47) = a (.wire 83 27) * a (.virt 16459) := by
  have c42036 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42037 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42038 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_11
  simp only [← c42036, ← c42037, ← c42038] at e_678_11
  have hr := e_678_11
  linear_combination hr

theorem publicBatchWrapper86_f13215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 51) = a (.wire 83 27) * a (.virt 16461) := by
  have c42039 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42040 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42041 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_12
  simp only [← c42039, ← c42040, ← c42041] at e_678_12
  have hr := e_678_12
  linear_combination hr

theorem publicBatchWrapper86_f13216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 55) = a (.wire 83 27) * a (.virt 16462) := by
  have c42042 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42043 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42044 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_13
  simp only [← c42042, ← c42043, ← c42044] at e_678_13
  have hr := e_678_13
  linear_combination hr

theorem publicBatchWrapper86_f13217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 59) = a (.wire 83 27) * a (.virt 16463) := by
  have c42045 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42046 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42047 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_678_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_14
  simp only [← c42045, ← c42046, ← c42047] at e_678_14
  have hr := e_678_14
  linear_combination hr

theorem publicBatchWrapper86_f13218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 63) = a (.wire 83 27) * a (.virt 16464) := by
  have c42048 := (publicBatchWrapper86_copies1314 a h).1
  have c42049 := (publicBatchWrapper86_copies1314 a h).2.1
  have c42050 := (publicBatchWrapper86_copies1314 a h).2.2.1
  have e_678_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_15
  simp only [← c42048, ← c42049, ← c42050] at e_678_15
  have hr := e_678_15
  linear_combination hr

theorem publicBatchWrapper86_f13219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 67) = a (.wire 83 27) * a (.virt 16466) := by
  have c42051 := (publicBatchWrapper86_copies1314 a h).2.2.2.1
  have c42052 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.1
  have c42053 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.1
  have e_678_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_16
  simp only [← c42051, ← c42052, ← c42053] at e_678_16
  have hr := e_678_16
  linear_combination hr

theorem publicBatchWrapper86_f13220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 71) = a (.wire 83 27) * a (.virt 16467) := by
  have c42054 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.1
  have c42055 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.1
  have c42056 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.1
  have e_678_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_17
  simp only [← c42054, ← c42055, ← c42056] at e_678_17
  have hr := e_678_17
  linear_combination hr

theorem publicBatchWrapper86_f13221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 75) = a (.wire 83 27) * a (.virt 16468) := by
  have c42057 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.1
  have c42058 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42059 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_18
  simp only [← c42057, ← c42058, ← c42059] at e_678_18
  have hr := e_678_18
  linear_combination hr

theorem publicBatchWrapper86_f13222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 79) = a (.wire 83 27) * a (.virt 16469) := by
  have c42060 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42061 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42062 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_19
  simp only [← c42060, ← c42061, ← c42062] at e_678_19
  have hr := e_678_19
  linear_combination hr

theorem publicBatchWrapper86_f13223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 3) = a (.wire 83 27) * a (.virt 16471) := by
  have c42063 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42064 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42065 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_0
  simp only [← c42063, ← c42064, ← c42065] at e_679_0
  have hr := e_679_0
  linear_combination hr

theorem publicBatchWrapper86_f13224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 7) = a (.wire 83 27) * a (.virt 16472) := by
  have c42066 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42067 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42068 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_1
  simp only [← c42066, ← c42067, ← c42068] at e_679_1
  have hr := e_679_1
  linear_combination hr

theorem publicBatchWrapper86_f13225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 11) = a (.wire 83 27) * a (.virt 16473) := by
  have c42069 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42070 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42071 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_2
  simp only [← c42069, ← c42070, ← c42071] at e_679_2
  have hr := e_679_2
  linear_combination hr

theorem publicBatchWrapper86_f13226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 15) = a (.wire 83 27) * a (.virt 16474) := by
  have c42072 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42073 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42074 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_3
  simp only [← c42072, ← c42073, ← c42074] at e_679_3
  have hr := e_679_3
  linear_combination hr

theorem publicBatchWrapper86_f13227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 19) = a (.wire 83 27) * a (.virt 16476) := by
  have c42075 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42076 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42077 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_4
  simp only [← c42075, ← c42076, ← c42077] at e_679_4
  have hr := e_679_4
  linear_combination hr

theorem publicBatchWrapper86_f13228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 23) = a (.wire 83 27) * a (.virt 16477) := by
  have c42078 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42079 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42080 := (publicBatchWrapper86_copies1315 a h).1
  have e_679_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_5
  simp only [← c42078, ← c42079, ← c42080] at e_679_5
  have hr := e_679_5
  linear_combination hr

theorem publicBatchWrapper86_f13229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 27) = a (.wire 83 27) * a (.virt 16478) := by
  have c42081 := (publicBatchWrapper86_copies1315 a h).2.1
  have c42082 := (publicBatchWrapper86_copies1315 a h).2.2.1
  have c42083 := (publicBatchWrapper86_copies1315 a h).2.2.2.1
  have e_679_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_6
  simp only [← c42081, ← c42082, ← c42083] at e_679_6
  have hr := e_679_6
  linear_combination hr

theorem publicBatchWrapper86_f13230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 31) = a (.wire 83 27) * a (.virt 16479) := by
  have c42084 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.1
  have c42085 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.1
  have c42086 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.1
  have e_679_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_7
  simp only [← c42084, ← c42085, ← c42086] at e_679_7
  have hr := e_679_7
  linear_combination hr

theorem publicBatchWrapper86_f13231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 35) = a (.wire 83 27) * a (.virt 16481) := by
  have c42087 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.1
  have c42088 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.1
  have c42089 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.1
  have e_679_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_8
  simp only [← c42087, ← c42088, ← c42089] at e_679_8
  have hr := e_679_8
  linear_combination hr

theorem publicBatchWrapper86_f13232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 39) = a (.wire 83 27) * a (.virt 16482) := by
  have c42090 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42091 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42092 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_9
  simp only [← c42090, ← c42091, ← c42092] at e_679_9
  have hr := e_679_9
  linear_combination hr

theorem publicBatchWrapper86_f13233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 43) = a (.wire 83 27) * a (.virt 16483) := by
  have c42093 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42094 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42095 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_10
  simp only [← c42093, ← c42094, ← c42095] at e_679_10
  have hr := e_679_10
  linear_combination hr

theorem publicBatchWrapper86_f13234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 47) = a (.wire 83 27) * a (.virt 16484) := by
  have c42096 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42097 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42098 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_11
  simp only [← c42096, ← c42097, ← c42098] at e_679_11
  have hr := e_679_11
  linear_combination hr

theorem publicBatchWrapper86_f13235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 51) = a (.wire 83 27) * a (.virt 16486) := by
  have c42099 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42100 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42101 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_12
  simp only [← c42099, ← c42100, ← c42101] at e_679_12
  have hr := e_679_12
  linear_combination hr

theorem publicBatchWrapper86_f13236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 55) = a (.wire 83 27) * a (.virt 16487) := by
  have c42102 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42103 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42104 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_13
  simp only [← c42102, ← c42103, ← c42104] at e_679_13
  have hr := e_679_13
  linear_combination hr

theorem publicBatchWrapper86_f13237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 59) = a (.wire 83 27) * a (.virt 16488) := by
  have c42105 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42106 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42107 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_14
  simp only [← c42105, ← c42106, ← c42107] at e_679_14
  have hr := e_679_14
  linear_combination hr

theorem publicBatchWrapper86_f13238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 63) = a (.wire 83 27) * a (.virt 16489) := by
  have c42108 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42109 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42110 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_15
  simp only [← c42108, ← c42109, ← c42110] at e_679_15
  have hr := e_679_15
  linear_combination hr

theorem publicBatchWrapper86_f13239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 67) = a (.wire 83 27) * a (.virt 16491) := by
  have c42111 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42112 := (publicBatchWrapper86_copies1316 a h).1
  have c42113 := (publicBatchWrapper86_copies1316 a h).2.1
  have e_679_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_16
  simp only [← c42111, ← c42112, ← c42113] at e_679_16
  have hr := e_679_16
  linear_combination hr

theorem publicBatchWrapper86_f13240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 71) = a (.wire 83 27) * a (.virt 16492) := by
  have c42114 := (publicBatchWrapper86_copies1316 a h).2.2.1
  have c42115 := (publicBatchWrapper86_copies1316 a h).2.2.2.1
  have c42116 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.1
  have e_679_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_17
  simp only [← c42114, ← c42115, ← c42116] at e_679_17
  have hr := e_679_17
  linear_combination hr

theorem publicBatchWrapper86_f13241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 75) = a (.wire 83 27) * a (.virt 16493) := by
  have c42117 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.1
  have c42118 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.1
  have c42119 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.1
  have e_679_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_18
  simp only [← c42117, ← c42118, ← c42119] at e_679_18
  have hr := e_679_18
  linear_combination hr

theorem publicBatchWrapper86_f13242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 79) = a (.wire 83 27) * a (.virt 16494) := by
  have c42120 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.1
  have c42121 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.1
  have c42122 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_679_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_19
  simp only [← c42120, ← c42121, ← c42122] at e_679_19
  have hr := e_679_19
  linear_combination hr

theorem publicBatchWrapper86_f13243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 3) = a (.wire 83 27) * a (.virt 16496) := by
  have c42123 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42124 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42125 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_0
  simp only [← c42123, ← c42124, ← c42125] at e_680_0
  have hr := e_680_0
  linear_combination hr

theorem publicBatchWrapper86_f13244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 7) = a (.wire 83 27) * a (.virt 16497) := by
  have c42126 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42127 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42128 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_1
  simp only [← c42126, ← c42127, ← c42128] at e_680_1
  have hr := e_680_1
  linear_combination hr

theorem publicBatchWrapper86_f13245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 11) = a (.wire 83 27) * a (.virt 16498) := by
  have c42129 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42130 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42131 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_2
  simp only [← c42129, ← c42130, ← c42131] at e_680_2
  have hr := e_680_2
  linear_combination hr

theorem publicBatchWrapper86_f13246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 15) = a (.wire 83 27) * a (.virt 16499) := by
  have c42132 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42133 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42134 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_3
  simp only [← c42132, ← c42133, ← c42134] at e_680_3
  have hr := e_680_3
  linear_combination hr

theorem publicBatchWrapper86_f13247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 19) = a (.wire 83 27) * a (.virt 16501) := by
  have c42135 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42136 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42137 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_4
  simp only [← c42135, ← c42136, ← c42137] at e_680_4
  have hr := e_680_4
  linear_combination hr

theorem publicBatchWrapper86_f13248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 23) = a (.wire 83 27) * a (.virt 16502) := by
  have c42138 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42139 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42140 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_5
  simp only [← c42138, ← c42139, ← c42140] at e_680_5
  have hr := e_680_5
  linear_combination hr

theorem publicBatchWrapper86_f13249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 27) = a (.wire 83 27) * a (.virt 16503) := by
  have c42141 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42142 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42143 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_680_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_6
  simp only [← c42141, ← c42142, ← c42143] at e_680_6
  have hr := e_680_6
  linear_combination hr

theorem publicBatchWrapper86_f13250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 31) = a (.wire 83 27) * a (.virt 16504) := by
  have c42144 := (publicBatchWrapper86_copies1317 a h).1
  have c42145 := (publicBatchWrapper86_copies1317 a h).2.1
  have c42146 := (publicBatchWrapper86_copies1317 a h).2.2.1
  have e_680_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_7
  simp only [← c42144, ← c42145, ← c42146] at e_680_7
  have hr := e_680_7
  linear_combination hr

theorem publicBatchWrapper86_f13251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 35) = a (.wire 83 27) * a (.virt 16506) := by
  have c42147 := (publicBatchWrapper86_copies1317 a h).2.2.2.1
  have c42148 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.1
  have c42149 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.1
  have e_680_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_8
  simp only [← c42147, ← c42148, ← c42149] at e_680_8
  have hr := e_680_8
  linear_combination hr

theorem publicBatchWrapper86_f13252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 39) = a (.wire 83 27) * a (.virt 16507) := by
  have c42150 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.1
  have c42151 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.1
  have c42152 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.1
  have e_680_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_9
  simp only [← c42150, ← c42151, ← c42152] at e_680_9
  have hr := e_680_9
  linear_combination hr

theorem publicBatchWrapper86_f13253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 43) = a (.wire 83 27) * a (.virt 16508) := by
  have c42153 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.1
  have c42154 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42155 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_10
  simp only [← c42153, ← c42154, ← c42155] at e_680_10
  have hr := e_680_10
  linear_combination hr

theorem publicBatchWrapper86_f13254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 47) = a (.wire 83 27) * a (.virt 16509) := by
  have c42156 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42157 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42158 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_11
  simp only [← c42156, ← c42157, ← c42158] at e_680_11
  have hr := e_680_11
  linear_combination hr

theorem publicBatchWrapper86_f13255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 51) = a (.wire 83 27) * a (.virt 16511) := by
  have c42159 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42160 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42161 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_12
  simp only [← c42159, ← c42160, ← c42161] at e_680_12
  have hr := e_680_12
  linear_combination hr

theorem publicBatchWrapper86_f13256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 55) = a (.wire 83 27) * a (.virt 16512) := by
  have c42162 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42163 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42164 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_13
  simp only [← c42162, ← c42163, ← c42164] at e_680_13
  have hr := e_680_13
  linear_combination hr

theorem publicBatchWrapper86_f13257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 59) = a (.wire 83 27) * a (.virt 16513) := by
  have c42165 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42166 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42167 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_14
  simp only [← c42165, ← c42166, ← c42167] at e_680_14
  have hr := e_680_14
  linear_combination hr

theorem publicBatchWrapper86_f13258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 63) = a (.wire 83 27) * a (.virt 16514) := by
  have c42168 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42169 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42170 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_15
  simp only [← c42168, ← c42169, ← c42170] at e_680_15
  have hr := e_680_15
  linear_combination hr

theorem publicBatchWrapper86_f13259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 67) = a (.wire 83 27) * a (.virt 16516) := by
  have c42171 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42172 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42173 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_16
  simp only [← c42171, ← c42172, ← c42173] at e_680_16
  have hr := e_680_16
  linear_combination hr

theorem publicBatchWrapper86_f13260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 71) = a (.wire 83 27) * a (.virt 16517) := by
  have c42174 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42175 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42176 := (publicBatchWrapper86_copies1318 a h).1
  have e_680_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_17
  simp only [← c42174, ← c42175, ← c42176] at e_680_17
  have hr := e_680_17
  linear_combination hr

theorem publicBatchWrapper86_f13261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 75) = a (.wire 83 27) * a (.virt 16518) := by
  have c42177 := (publicBatchWrapper86_copies1318 a h).2.1
  have c42178 := (publicBatchWrapper86_copies1318 a h).2.2.1
  have c42179 := (publicBatchWrapper86_copies1318 a h).2.2.2.1
  have e_680_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_18
  simp only [← c42177, ← c42178, ← c42179] at e_680_18
  have hr := e_680_18
  linear_combination hr

theorem publicBatchWrapper86_f13262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 79) = a (.wire 83 27) * a (.virt 16519) := by
  have c42180 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.1
  have c42181 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.1
  have c42182 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.1
  have e_680_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_19
  simp only [← c42180, ← c42181, ← c42182] at e_680_19
  have hr := e_680_19
  linear_combination hr

theorem publicBatchWrapper86_f13263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 3) = a (.wire 83 27) * a (.virt 16521) := by
  have c42183 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.1
  have c42184 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.1
  have c42185 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.1
  have e_681_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_0
  simp only [← c42183, ← c42184, ← c42185] at e_681_0
  have hr := e_681_0
  linear_combination hr

theorem publicBatchWrapper86_f13264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 7) = a (.wire 83 27) * a (.virt 16522) := by
  have c42186 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42187 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42188 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_1
  simp only [← c42186, ← c42187, ← c42188] at e_681_1
  have hr := e_681_1
  linear_combination hr

theorem publicBatchWrapper86_f13265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 11) = a (.wire 83 27) * a (.virt 16523) := by
  have c42189 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42190 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42191 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_2
  simp only [← c42189, ← c42190, ← c42191] at e_681_2
  have hr := e_681_2
  linear_combination hr

theorem publicBatchWrapper86_f13266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 15) = a (.wire 83 27) * a (.virt 16524) := by
  have c42192 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42193 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42194 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_3
  simp only [← c42192, ← c42193, ← c42194] at e_681_3
  have hr := e_681_3
  linear_combination hr

theorem publicBatchWrapper86_f13267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 19) = a (.wire 83 27) * a (.virt 16526) := by
  have c42195 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42196 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42197 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_4
  simp only [← c42195, ← c42196, ← c42197] at e_681_4
  have hr := e_681_4
  linear_combination hr

theorem publicBatchWrapper86_f13268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 23) = a (.wire 83 27) * a (.virt 16527) := by
  have c42198 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42199 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42200 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_5
  simp only [← c42198, ← c42199, ← c42200] at e_681_5
  have hr := e_681_5
  linear_combination hr

theorem publicBatchWrapper86_f13269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 27) = a (.wire 83 27) * a (.virt 16528) := by
  have c42201 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42202 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42203 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_6
  simp only [← c42201, ← c42202, ← c42203] at e_681_6
  have hr := e_681_6
  linear_combination hr

theorem publicBatchWrapper86_f13270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 31) = a (.wire 83 27) * a (.virt 16529) := by
  have c42204 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42205 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42206 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_7
  simp only [← c42204, ← c42205, ← c42206] at e_681_7
  have hr := e_681_7
  linear_combination hr

theorem publicBatchWrapper86_f13271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 35) = a (.wire 83 27) * a (.virt 16531) := by
  have c42207 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42208 := (publicBatchWrapper86_copies1319 a h).1
  have c42209 := (publicBatchWrapper86_copies1319 a h).2.1
  have e_681_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_8
  simp only [← c42207, ← c42208, ← c42209] at e_681_8
  have hr := e_681_8
  linear_combination hr

theorem publicBatchWrapper86_f13272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 39) = a (.wire 83 27) * a (.virt 16532) := by
  have c42210 := (publicBatchWrapper86_copies1319 a h).2.2.1
  have c42211 := (publicBatchWrapper86_copies1319 a h).2.2.2.1
  have c42212 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.1
  have e_681_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_9
  simp only [← c42210, ← c42211, ← c42212] at e_681_9
  have hr := e_681_9
  linear_combination hr

theorem publicBatchWrapper86_f13273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 43) = a (.wire 83 27) * a (.virt 16533) := by
  have c42213 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.1
  have c42214 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.1
  have c42215 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.1
  have e_681_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_10
  simp only [← c42213, ← c42214, ← c42215] at e_681_10
  have hr := e_681_10
  linear_combination hr

theorem publicBatchWrapper86_f13274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 47) = a (.wire 83 27) * a (.virt 16534) := by
  have c42216 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.1
  have c42217 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.1
  have c42218 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_681_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_11
  simp only [← c42216, ← c42217, ← c42218] at e_681_11
  have hr := e_681_11
  linear_combination hr

theorem publicBatchWrapper86_f13275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 51) = a (.wire 83 27) * a (.virt 16536) := by
  have c42219 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42220 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42221 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_12
  simp only [← c42219, ← c42220, ← c42221] at e_681_12
  have hr := e_681_12
  linear_combination hr

theorem publicBatchWrapper86_f13276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 55) = a (.wire 83 27) * a (.virt 16537) := by
  have c42222 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42223 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42224 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_13
  simp only [← c42222, ← c42223, ← c42224] at e_681_13
  have hr := e_681_13
  linear_combination hr

theorem publicBatchWrapper86_f13277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 59) = a (.wire 83 27) * a (.virt 16538) := by
  have c42225 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42226 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42227 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_14
  simp only [← c42225, ← c42226, ← c42227] at e_681_14
  have hr := e_681_14
  linear_combination hr

theorem publicBatchWrapper86_f13278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 63) = a (.wire 83 27) * a (.virt 16539) := by
  have c42228 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42229 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42230 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_15
  simp only [← c42228, ← c42229, ← c42230] at e_681_15
  have hr := e_681_15
  linear_combination hr

theorem publicBatchWrapper86_f13279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 67) = a (.wire 83 27) * a (.virt 16541) := by
  have c42231 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42232 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42233 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_16
  simp only [← c42231, ← c42232, ← c42233] at e_681_16
  have hr := e_681_16
  linear_combination hr

theorem publicBatchWrapper86_f13280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 71) = a (.wire 83 27) * a (.virt 16542) := by
  have c42234 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42235 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42236 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_17
  simp only [← c42234, ← c42235, ← c42236] at e_681_17
  have hr := e_681_17
  linear_combination hr

theorem publicBatchWrapper86_f13281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 75) = a (.wire 83 27) * a (.virt 16543) := by
  have c42237 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42238 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42239 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_681_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_18
  simp only [← c42237, ← c42238, ← c42239] at e_681_18
  have hr := e_681_18
  linear_combination hr

theorem publicBatchWrapper86_f13282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 79) = a (.wire 83 27) * a (.virt 16544) := by
  have c42240 := (publicBatchWrapper86_copies1320 a h).1
  have c42241 := (publicBatchWrapper86_copies1320 a h).2.1
  have c42242 := (publicBatchWrapper86_copies1320 a h).2.2.1
  have e_681_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_19
  simp only [← c42240, ← c42241, ← c42242] at e_681_19
  have hr := e_681_19
  linear_combination hr

theorem publicBatchWrapper86_f13283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 3) = a (.wire 83 27) * a (.virt 16546) := by
  have c42243 := (publicBatchWrapper86_copies1320 a h).2.2.2.1
  have c42244 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.1
  have c42245 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.1
  have e_682_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_0
  simp only [← c42243, ← c42244, ← c42245] at e_682_0
  have hr := e_682_0
  linear_combination hr

theorem publicBatchWrapper86_f13284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 7) = a (.wire 83 27) * a (.virt 16547) := by
  have c42246 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.1
  have c42247 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.1
  have c42248 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.1
  have e_682_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_1
  simp only [← c42246, ← c42247, ← c42248] at e_682_1
  have hr := e_682_1
  linear_combination hr

theorem publicBatchWrapper86_f13285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 11) = a (.wire 83 27) * a (.virt 16548) := by
  have c42249 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.1
  have c42250 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42251 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_2
  simp only [← c42249, ← c42250, ← c42251] at e_682_2
  have hr := e_682_2
  linear_combination hr

theorem publicBatchWrapper86_f13286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 15) = a (.wire 83 27) * a (.virt 16549) := by
  have c42252 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42253 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42254 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_3
  simp only [← c42252, ← c42253, ← c42254] at e_682_3
  have hr := e_682_3
  linear_combination hr

theorem publicBatchWrapper86_f13287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 19) = a (.wire 83 27) * a (.virt 16551) := by
  have c42255 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42256 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42257 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_4
  simp only [← c42255, ← c42256, ← c42257] at e_682_4
  have hr := e_682_4
  linear_combination hr

theorem publicBatchWrapper86_f13288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 23) = a (.wire 83 27) * a (.virt 16552) := by
  have c42258 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42259 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42260 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_5
  simp only [← c42258, ← c42259, ← c42260] at e_682_5
  have hr := e_682_5
  linear_combination hr

theorem publicBatchWrapper86_f13289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 27) = a (.wire 83 27) * a (.virt 16553) := by
  have c42261 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42262 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42263 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_6
  simp only [← c42261, ← c42262, ← c42263] at e_682_6
  have hr := e_682_6
  linear_combination hr

theorem publicBatchWrapper86_f13290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 31) = a (.wire 83 27) * a (.virt 16554) := by
  have c42264 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42265 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42266 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_7
  simp only [← c42264, ← c42265, ← c42266] at e_682_7
  have hr := e_682_7
  linear_combination hr

theorem publicBatchWrapper86_f13291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 35) = a (.wire 83 27) * a (.virt 16556) := by
  have c42267 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42268 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42269 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_8
  simp only [← c42267, ← c42268, ← c42269] at e_682_8
  have hr := e_682_8
  linear_combination hr

theorem publicBatchWrapper86_f13292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 39) = a (.wire 83 27) * a (.virt 16557) := by
  have c42270 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42271 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42272 := (publicBatchWrapper86_copies1321 a h).1
  have e_682_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_9
  simp only [← c42270, ← c42271, ← c42272] at e_682_9
  have hr := e_682_9
  linear_combination hr

theorem publicBatchWrapper86_f13293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 43) = a (.wire 83 27) * a (.virt 16558) := by
  have c42273 := (publicBatchWrapper86_copies1321 a h).2.1
  have c42274 := (publicBatchWrapper86_copies1321 a h).2.2.1
  have c42275 := (publicBatchWrapper86_copies1321 a h).2.2.2.1
  have e_682_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_10
  simp only [← c42273, ← c42274, ← c42275] at e_682_10
  have hr := e_682_10
  linear_combination hr

theorem publicBatchWrapper86_f13294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 47) = a (.wire 83 27) * a (.virt 16559) := by
  have c42276 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.1
  have c42277 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.1
  have c42278 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.1
  have e_682_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_11
  simp only [← c42276, ← c42277, ← c42278] at e_682_11
  have hr := e_682_11
  linear_combination hr

theorem publicBatchWrapper86_f13295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 51) = a (.wire 83 27) * a (.virt 16561) := by
  have c42279 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.1
  have c42280 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.1
  have c42281 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.1
  have e_682_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_12
  simp only [← c42279, ← c42280, ← c42281] at e_682_12
  have hr := e_682_12
  linear_combination hr

theorem publicBatchWrapper86_f13296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 55) = a (.wire 83 27) * a (.virt 16562) := by
  have c42282 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42283 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42284 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_13
  simp only [← c42282, ← c42283, ← c42284] at e_682_13
  have hr := e_682_13
  linear_combination hr

theorem publicBatchWrapper86_f13297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 59) = a (.wire 83 27) * a (.virt 16563) := by
  have c42285 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42286 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42287 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_14
  simp only [← c42285, ← c42286, ← c42287] at e_682_14
  have hr := e_682_14
  linear_combination hr

theorem publicBatchWrapper86_f13298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 63) = a (.wire 83 27) * a (.virt 16564) := by
  have c42288 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42289 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42290 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_15
  simp only [← c42288, ← c42289, ← c42290] at e_682_15
  have hr := e_682_15
  linear_combination hr

theorem publicBatchWrapper86_f13299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 67) = a (.wire 83 27) * a (.virt 16566) := by
  have c42291 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42292 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42293 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_16
  simp only [← c42291, ← c42292, ← c42293] at e_682_16
  have hr := e_682_16
  linear_combination hr

theorem publicBatchWrapper86_f13300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 71) = a (.wire 83 27) * a (.virt 16567) := by
  have c42294 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42295 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42296 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_17
  simp only [← c42294, ← c42295, ← c42296] at e_682_17
  have hr := e_682_17
  linear_combination hr

theorem publicBatchWrapper86_f13301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 75) = a (.wire 83 27) * a (.virt 16568) := by
  have c42297 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42298 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42299 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_18
  simp only [← c42297, ← c42298, ← c42299] at e_682_18
  have hr := e_682_18
  linear_combination hr

theorem publicBatchWrapper86_f13302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 79) = a (.wire 83 27) * a (.virt 16569) := by
  have c42300 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42301 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42302 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_19
  simp only [← c42300, ← c42301, ← c42302] at e_682_19
  have hr := e_682_19
  linear_combination hr

theorem publicBatchWrapper86_f13303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 3) = a (.wire 83 63) * a (.virt 16611) := by
  have c42303 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42304 := (publicBatchWrapper86_copies1322 a h).1
  have c42305 := (publicBatchWrapper86_copies1322 a h).2.1
  have e_683_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_0
  simp only [← c42303, ← c42304, ← c42305] at e_683_0
  have hr := e_683_0
  linear_combination hr

theorem publicBatchWrapper86_f13304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 7) = a (.wire 83 63) * a (.virt 16612) := by
  have c42306 := (publicBatchWrapper86_copies1322 a h).2.2.1
  have c42307 := (publicBatchWrapper86_copies1322 a h).2.2.2.1
  have c42308 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.1
  have e_683_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_1
  simp only [← c42306, ← c42307, ← c42308] at e_683_1
  have hr := e_683_1
  linear_combination hr

theorem publicBatchWrapper86_f13305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 11) = a (.wire 83 63) * a (.virt 16613) := by
  have c42309 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.1
  have c42310 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.1
  have c42311 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.1
  have e_683_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_2
  simp only [← c42309, ← c42310, ← c42311] at e_683_2
  have hr := e_683_2
  linear_combination hr

theorem publicBatchWrapper86_f13306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 15) = a (.wire 83 63) * a (.virt 16614) := by
  have c42312 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.1
  have c42313 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.1
  have c42314 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_683_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_3
  simp only [← c42312, ← c42313, ← c42314] at e_683_3
  have hr := e_683_3
  linear_combination hr

theorem publicBatchWrapper86_f13307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 19) = a (.wire 83 63) * a (.virt 16616) := by
  have c42315 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42316 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42317 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_4
  simp only [← c42315, ← c42316, ← c42317] at e_683_4
  have hr := e_683_4
  linear_combination hr

theorem publicBatchWrapper86_f13308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 23) = a (.wire 83 63) * a (.virt 16617) := by
  have c42318 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42319 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42320 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_5
  simp only [← c42318, ← c42319, ← c42320] at e_683_5
  have hr := e_683_5
  linear_combination hr

theorem publicBatchWrapper86_f13309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 27) = a (.wire 83 63) * a (.virt 16618) := by
  have c42321 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42322 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42323 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_6
  simp only [← c42321, ← c42322, ← c42323] at e_683_6
  have hr := e_683_6
  linear_combination hr

theorem publicBatchWrapper86_f13310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 31) = a (.wire 83 63) * a (.virt 16619) := by
  have c42324 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42325 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42326 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_7
  simp only [← c42324, ← c42325, ← c42326] at e_683_7
  have hr := e_683_7
  linear_combination hr

theorem publicBatchWrapper86_f13311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 35) = a (.wire 83 63) * a (.virt 16621) := by
  have c42327 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42328 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42329 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_8
  simp only [← c42327, ← c42328, ← c42329] at e_683_8
  have hr := e_683_8
  linear_combination hr

theorem publicBatchWrapper86_f13312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 39) = a (.wire 83 63) * a (.virt 16622) := by
  have c42330 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42331 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42332 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_9
  simp only [← c42330, ← c42331, ← c42332] at e_683_9
  have hr := e_683_9
  linear_combination hr

theorem publicBatchWrapper86_f13313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 43) = a (.wire 83 63) * a (.virt 16623) := by
  have c42333 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42334 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42335 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_683_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_10
  simp only [← c42333, ← c42334, ← c42335] at e_683_10
  have hr := e_683_10
  linear_combination hr

theorem publicBatchWrapper86_f13314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 47) = a (.wire 83 63) * a (.virt 16624) := by
  have c42336 := (publicBatchWrapper86_copies1323 a h).1
  have c42337 := (publicBatchWrapper86_copies1323 a h).2.1
  have c42338 := (publicBatchWrapper86_copies1323 a h).2.2.1
  have e_683_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_11
  simp only [← c42336, ← c42337, ← c42338] at e_683_11
  have hr := e_683_11
  linear_combination hr

theorem publicBatchWrapper86_f13315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 51) = a (.wire 83 63) * a (.virt 16626) := by
  have c42339 := (publicBatchWrapper86_copies1323 a h).2.2.2.1
  have c42340 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.1
  have c42341 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.1
  have e_683_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_12
  simp only [← c42339, ← c42340, ← c42341] at e_683_12
  have hr := e_683_12
  linear_combination hr

theorem publicBatchWrapper86_f13316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 55) = a (.wire 83 63) * a (.virt 16627) := by
  have c42342 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.1
  have c42343 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.1
  have c42344 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.1
  have e_683_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_13
  simp only [← c42342, ← c42343, ← c42344] at e_683_13
  have hr := e_683_13
  linear_combination hr

theorem publicBatchWrapper86_f13317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 59) = a (.wire 83 63) * a (.virt 16628) := by
  have c42345 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.1
  have c42346 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42347 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_14
  simp only [← c42345, ← c42346, ← c42347] at e_683_14
  have hr := e_683_14
  linear_combination hr

theorem publicBatchWrapper86_f13318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 63) = a (.wire 83 63) * a (.virt 16629) := by
  have c42348 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42349 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42350 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_15
  simp only [← c42348, ← c42349, ← c42350] at e_683_15
  have hr := e_683_15
  linear_combination hr

theorem publicBatchWrapper86_f13319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 67) = a (.wire 83 63) * a (.virt 16631) := by
  have c42351 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42352 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42353 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_16
  simp only [← c42351, ← c42352, ← c42353] at e_683_16
  have hr := e_683_16
  linear_combination hr

theorem publicBatchWrapper86_f13320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 71) = a (.wire 83 63) * a (.virt 16632) := by
  have c42354 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42355 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42356 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_17
  simp only [← c42354, ← c42355, ← c42356] at e_683_17
  have hr := e_683_17
  linear_combination hr

theorem publicBatchWrapper86_f13321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 75) = a (.wire 83 63) * a (.virt 16633) := by
  have c42357 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42358 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42359 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_18
  simp only [← c42357, ← c42358, ← c42359] at e_683_18
  have hr := e_683_18
  linear_combination hr

theorem publicBatchWrapper86_f13322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 79) = a (.wire 83 63) * a (.virt 16634) := by
  have c42360 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42361 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42362 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_19
  simp only [← c42360, ← c42361, ← c42362] at e_683_19
  have hr := e_683_19
  linear_combination hr

theorem publicBatchWrapper86_f13323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 3) = a (.wire 83 63) * a (.virt 16636) := by
  have c42363 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42364 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42365 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_0
  simp only [← c42363, ← c42364, ← c42365] at e_684_0
  have hr := e_684_0
  linear_combination hr

theorem publicBatchWrapper86_f13324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 7) = a (.wire 83 63) * a (.virt 16637) := by
  have c42366 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42367 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42368 := (publicBatchWrapper86_copies1324 a h).1
  have e_684_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_1
  simp only [← c42366, ← c42367, ← c42368] at e_684_1
  have hr := e_684_1
  linear_combination hr

theorem publicBatchWrapper86_f13325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 11) = a (.wire 83 63) * a (.virt 16638) := by
  have c42369 := (publicBatchWrapper86_copies1324 a h).2.1
  have c42370 := (publicBatchWrapper86_copies1324 a h).2.2.1
  have c42371 := (publicBatchWrapper86_copies1324 a h).2.2.2.1
  have e_684_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_2
  simp only [← c42369, ← c42370, ← c42371] at e_684_2
  have hr := e_684_2
  linear_combination hr

theorem publicBatchWrapper86_f13326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 15) = a (.wire 83 63) * a (.virt 16639) := by
  have c42372 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.1
  have c42373 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.1
  have c42374 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.1
  have e_684_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_3
  simp only [← c42372, ← c42373, ← c42374] at e_684_3
  have hr := e_684_3
  linear_combination hr

theorem publicBatchWrapper86_f13327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 19) = a (.wire 83 63) * a (.virt 16641) := by
  have c42375 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.1
  have c42376 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.1
  have c42377 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.1
  have e_684_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_4
  simp only [← c42375, ← c42376, ← c42377] at e_684_4
  have hr := e_684_4
  linear_combination hr

theorem publicBatchWrapper86_f13328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 23) = a (.wire 83 63) * a (.virt 16642) := by
  have c42378 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42379 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42380 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_5
  simp only [← c42378, ← c42379, ← c42380] at e_684_5
  have hr := e_684_5
  linear_combination hr

theorem publicBatchWrapper86_f13329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 27) = a (.wire 83 63) * a (.virt 16643) := by
  have c42381 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42382 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42383 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_6
  simp only [← c42381, ← c42382, ← c42383] at e_684_6
  have hr := e_684_6
  linear_combination hr

theorem publicBatchWrapper86_f13330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 31) = a (.wire 83 63) * a (.virt 16644) := by
  have c42384 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42385 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42386 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_7
  simp only [← c42384, ← c42385, ← c42386] at e_684_7
  have hr := e_684_7
  linear_combination hr

theorem publicBatchWrapper86_f13331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 35) = a (.wire 83 63) * a (.virt 16646) := by
  have c42387 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42388 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42389 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_8
  simp only [← c42387, ← c42388, ← c42389] at e_684_8
  have hr := e_684_8
  linear_combination hr

theorem publicBatchWrapper86_f13332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 39) = a (.wire 83 63) * a (.virt 16647) := by
  have c42390 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42391 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42392 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_9
  simp only [← c42390, ← c42391, ← c42392] at e_684_9
  have hr := e_684_9
  linear_combination hr

theorem publicBatchWrapper86_f13333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 43) = a (.wire 83 63) * a (.virt 16648) := by
  have c42393 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42394 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42395 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_10
  simp only [← c42393, ← c42394, ← c42395] at e_684_10
  have hr := e_684_10
  linear_combination hr

theorem publicBatchWrapper86_f13334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 47) = a (.wire 83 63) * a (.virt 16649) := by
  have c42396 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42397 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42398 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_11
  simp only [← c42396, ← c42397, ← c42398] at e_684_11
  have hr := e_684_11
  linear_combination hr

theorem publicBatchWrapper86_f13335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 51) = a (.wire 83 63) * a (.virt 16651) := by
  have c42399 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42400 := (publicBatchWrapper86_copies1325 a h).1
  have c42401 := (publicBatchWrapper86_copies1325 a h).2.1
  have e_684_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_12
  simp only [← c42399, ← c42400, ← c42401] at e_684_12
  have hr := e_684_12
  linear_combination hr

theorem publicBatchWrapper86_f13336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 55) = a (.wire 83 63) * a (.virt 16652) := by
  have c42402 := (publicBatchWrapper86_copies1325 a h).2.2.1
  have c42403 := (publicBatchWrapper86_copies1325 a h).2.2.2.1
  have c42404 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.1
  have e_684_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_13
  simp only [← c42402, ← c42403, ← c42404] at e_684_13
  have hr := e_684_13
  linear_combination hr

theorem publicBatchWrapper86_f13337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 59) = a (.wire 83 63) * a (.virt 16653) := by
  have c42405 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.1
  have c42406 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.1
  have c42407 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.1
  have e_684_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_14
  simp only [← c42405, ← c42406, ← c42407] at e_684_14
  have hr := e_684_14
  linear_combination hr

theorem publicBatchWrapper86_f13338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 63) = a (.wire 83 63) * a (.virt 16654) := by
  have c42408 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.1
  have c42409 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.1
  have c42410 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_684_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_15
  simp only [← c42408, ← c42409, ← c42410] at e_684_15
  have hr := e_684_15
  linear_combination hr

theorem publicBatchWrapper86_f13339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 67) = a (.wire 83 63) * a (.virt 16656) := by
  have c42411 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42412 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42413 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_16
  simp only [← c42411, ← c42412, ← c42413] at e_684_16
  have hr := e_684_16
  linear_combination hr

theorem publicBatchWrapper86_f13340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 71) = a (.wire 83 63) * a (.virt 16657) := by
  have c42414 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42415 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42416 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_17
  simp only [← c42414, ← c42415, ← c42416] at e_684_17
  have hr := e_684_17
  linear_combination hr

theorem publicBatchWrapper86_f13341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 75) = a (.wire 83 63) * a (.virt 16658) := by
  have c42417 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42418 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42419 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_18
  simp only [← c42417, ← c42418, ← c42419] at e_684_18
  have hr := e_684_18
  linear_combination hr

theorem publicBatchWrapper86_f13342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 79) = a (.wire 83 63) * a (.virt 16659) := by
  have c42420 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42421 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42422 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_19
  simp only [← c42420, ← c42421, ← c42422] at e_684_19
  have hr := e_684_19
  linear_combination hr

theorem publicBatchWrapper86_f13343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 3) = a (.wire 83 63) * a (.virt 16661) := by
  have c42423 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42424 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42425 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_0
  simp only [← c42423, ← c42424, ← c42425] at e_685_0
  have hr := e_685_0
  linear_combination hr

theorem publicBatchWrapper86_f13344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 7) = a (.wire 83 63) * a (.virt 16662) := by
  have c42426 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42427 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42428 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_1
  simp only [← c42426, ← c42427, ← c42428] at e_685_1
  have hr := e_685_1
  linear_combination hr

theorem publicBatchWrapper86_f13345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 11) = a (.wire 83 63) * a (.virt 16663) := by
  have c42429 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42430 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42431 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_685_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_2
  simp only [← c42429, ← c42430, ← c42431] at e_685_2
  have hr := e_685_2
  linear_combination hr

theorem publicBatchWrapper86_f13346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 15) = a (.wire 83 63) * a (.virt 16664) := by
  have c42432 := (publicBatchWrapper86_copies1326 a h).1
  have c42433 := (publicBatchWrapper86_copies1326 a h).2.1
  have c42434 := (publicBatchWrapper86_copies1326 a h).2.2.1
  have e_685_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_3
  simp only [← c42432, ← c42433, ← c42434] at e_685_3
  have hr := e_685_3
  linear_combination hr

theorem publicBatchWrapper86_f13347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 19) = a (.wire 83 63) * a (.virt 16666) := by
  have c42435 := (publicBatchWrapper86_copies1326 a h).2.2.2.1
  have c42436 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.1
  have c42437 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.1
  have e_685_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_4
  simp only [← c42435, ← c42436, ← c42437] at e_685_4
  have hr := e_685_4
  linear_combination hr

theorem publicBatchWrapper86_f13348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 23) = a (.wire 83 63) * a (.virt 16667) := by
  have c42438 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.1
  have c42439 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.1
  have c42440 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.1
  have e_685_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_5
  simp only [← c42438, ← c42439, ← c42440] at e_685_5
  have hr := e_685_5
  linear_combination hr

theorem publicBatchWrapper86_f13349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 27) = a (.wire 83 63) * a (.virt 16668) := by
  have c42441 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.1
  have c42442 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42443 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_6
  simp only [← c42441, ← c42442, ← c42443] at e_685_6
  have hr := e_685_6
  linear_combination hr

theorem publicBatchWrapper86_f13350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 31) = a (.wire 83 63) * a (.virt 16669) := by
  have c42444 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42445 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42446 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_7
  simp only [← c42444, ← c42445, ← c42446] at e_685_7
  have hr := e_685_7
  linear_combination hr

theorem publicBatchWrapper86_f13351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 35) = a (.wire 83 63) * a (.virt 16671) := by
  have c42447 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42448 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42449 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_8
  simp only [← c42447, ← c42448, ← c42449] at e_685_8
  have hr := e_685_8
  linear_combination hr

theorem publicBatchWrapper86_f13352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 39) = a (.wire 83 63) * a (.virt 16672) := by
  have c42450 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42451 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42452 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_9
  simp only [← c42450, ← c42451, ← c42452] at e_685_9
  have hr := e_685_9
  linear_combination hr

theorem publicBatchWrapper86_f13353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 43) = a (.wire 83 63) * a (.virt 16673) := by
  have c42453 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42454 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42455 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_10
  simp only [← c42453, ← c42454, ← c42455] at e_685_10
  have hr := e_685_10
  linear_combination hr

theorem publicBatchWrapper86_f13354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 47) = a (.wire 83 63) * a (.virt 16674) := by
  have c42456 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42457 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42458 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_11
  simp only [← c42456, ← c42457, ← c42458] at e_685_11
  have hr := e_685_11
  linear_combination hr

theorem publicBatchWrapper86_f13355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 51) = a (.wire 83 63) * a (.virt 16676) := by
  have c42459 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42460 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42461 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_12
  simp only [← c42459, ← c42460, ← c42461] at e_685_12
  have hr := e_685_12
  linear_combination hr

theorem publicBatchWrapper86_f13356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 55) = a (.wire 83 63) * a (.virt 16677) := by
  have c42462 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42463 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42464 := (publicBatchWrapper86_copies1327 a h).1
  have e_685_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_13
  simp only [← c42462, ← c42463, ← c42464] at e_685_13
  have hr := e_685_13
  linear_combination hr

theorem publicBatchWrapper86_f13357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 59) = a (.wire 83 63) * a (.virt 16678) := by
  have c42465 := (publicBatchWrapper86_copies1327 a h).2.1
  have c42466 := (publicBatchWrapper86_copies1327 a h).2.2.1
  have c42467 := (publicBatchWrapper86_copies1327 a h).2.2.2.1
  have e_685_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_14
  simp only [← c42465, ← c42466, ← c42467] at e_685_14
  have hr := e_685_14
  linear_combination hr

theorem publicBatchWrapper86_f13358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 63) = a (.wire 83 63) * a (.virt 16679) := by
  have c42468 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.1
  have c42469 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.1
  have c42470 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.1
  have e_685_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_15
  simp only [← c42468, ← c42469, ← c42470] at e_685_15
  have hr := e_685_15
  linear_combination hr

theorem publicBatchWrapper86_f13359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 67) = a (.wire 83 63) * a (.virt 16681) := by
  have c42471 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.1
  have c42472 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.1
  have c42473 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.1
  have e_685_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_16
  simp only [← c42471, ← c42472, ← c42473] at e_685_16
  have hr := e_685_16
  linear_combination hr

theorem publicBatchWrapper86_f13360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 71) = a (.wire 83 63) * a (.virt 16682) := by
  have c42474 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42475 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42476 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_17
  simp only [← c42474, ← c42475, ← c42476] at e_685_17
  have hr := e_685_17
  linear_combination hr

theorem publicBatchWrapper86_f13361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 75) = a (.wire 83 63) * a (.virt 16683) := by
  have c42477 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42478 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42479 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_18
  simp only [← c42477, ← c42478, ← c42479] at e_685_18
  have hr := e_685_18
  linear_combination hr

theorem publicBatchWrapper86_f13362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 79) = a (.wire 83 63) * a (.virt 16684) := by
  have c42480 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42481 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42482 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_19
  simp only [← c42480, ← c42481, ← c42482] at e_685_19
  have hr := e_685_19
  linear_combination hr

theorem publicBatchWrapper86_f13363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 3) = a (.wire 83 63) * a (.virt 16686) := by
  have c42483 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42484 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42485 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_0
  simp only [← c42483, ← c42484, ← c42485] at e_686_0
  have hr := e_686_0
  linear_combination hr

theorem publicBatchWrapper86_f13364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 7) = a (.wire 83 63) * a (.virt 16687) := by
  have c42486 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42487 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42488 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_1
  simp only [← c42486, ← c42487, ← c42488] at e_686_1
  have hr := e_686_1
  linear_combination hr

theorem publicBatchWrapper86_f13365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 11) = a (.wire 83 63) * a (.virt 16688) := by
  have c42489 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42490 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42491 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_2
  simp only [← c42489, ← c42490, ← c42491] at e_686_2
  have hr := e_686_2
  linear_combination hr

theorem publicBatchWrapper86_f13366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 15) = a (.wire 83 63) * a (.virt 16689) := by
  have c42492 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42493 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42494 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_3
  simp only [← c42492, ← c42493, ← c42494] at e_686_3
  have hr := e_686_3
  linear_combination hr

theorem publicBatchWrapper86_f13367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 19) = a (.wire 83 63) * a (.virt 16691) := by
  have c42495 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42496 := (publicBatchWrapper86_copies1328 a h).1
  have c42497 := (publicBatchWrapper86_copies1328 a h).2.1
  have e_686_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_4
  simp only [← c42495, ← c42496, ← c42497] at e_686_4
  have hr := e_686_4
  linear_combination hr

theorem publicBatchWrapper86_f13368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 23) = a (.wire 83 63) * a (.virt 16692) := by
  have c42498 := (publicBatchWrapper86_copies1328 a h).2.2.1
  have c42499 := (publicBatchWrapper86_copies1328 a h).2.2.2.1
  have c42500 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.1
  have e_686_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_5
  simp only [← c42498, ← c42499, ← c42500] at e_686_5
  have hr := e_686_5
  linear_combination hr

theorem publicBatchWrapper86_f13369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 27) = a (.wire 83 63) * a (.virt 16693) := by
  have c42501 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.1
  have c42502 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.1
  have c42503 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.1
  have e_686_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_6
  simp only [← c42501, ← c42502, ← c42503] at e_686_6
  have hr := e_686_6
  linear_combination hr

theorem publicBatchWrapper86_f13370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 31) = a (.wire 83 63) * a (.virt 16694) := by
  have c42504 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.1
  have c42505 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.1
  have c42506 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_686_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_7
  simp only [← c42504, ← c42505, ← c42506] at e_686_7
  have hr := e_686_7
  linear_combination hr

theorem publicBatchWrapper86_f13371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 35) = a (.wire 83 63) * a (.virt 16696) := by
  have c42507 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42508 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42509 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_8
  simp only [← c42507, ← c42508, ← c42509] at e_686_8
  have hr := e_686_8
  linear_combination hr

theorem publicBatchWrapper86_f13372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 39) = a (.wire 83 63) * a (.virt 16697) := by
  have c42510 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42511 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42512 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_9
  simp only [← c42510, ← c42511, ← c42512] at e_686_9
  have hr := e_686_9
  linear_combination hr

theorem publicBatchWrapper86_f13373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 43) = a (.wire 83 63) * a (.virt 16698) := by
  have c42513 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42514 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42515 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_10
  simp only [← c42513, ← c42514, ← c42515] at e_686_10
  have hr := e_686_10
  linear_combination hr

theorem publicBatchWrapper86_f13374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 47) = a (.wire 83 63) * a (.virt 16699) := by
  have c42516 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42517 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42518 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_11
  simp only [← c42516, ← c42517, ← c42518] at e_686_11
  have hr := e_686_11
  linear_combination hr

theorem publicBatchWrapper86_f13375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 51) = a (.wire 83 63) * a (.virt 16701) := by
  have c42519 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42520 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42521 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_12
  simp only [← c42519, ← c42520, ← c42521] at e_686_12
  have hr := e_686_12
  linear_combination hr

theorem publicBatchWrapper86_f13376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 55) = a (.wire 83 63) * a (.virt 16702) := by
  have c42522 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42523 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42524 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_13
  simp only [← c42522, ← c42523, ← c42524] at e_686_13
  have hr := e_686_13
  linear_combination hr

theorem publicBatchWrapper86_f13377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 59) = a (.wire 83 63) * a (.virt 16703) := by
  have c42525 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42526 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42527 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_686_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_14
  simp only [← c42525, ← c42526, ← c42527] at e_686_14
  have hr := e_686_14
  linear_combination hr

theorem publicBatchWrapper86_f13378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 63) = a (.wire 83 63) * a (.virt 16704) := by
  have c42528 := (publicBatchWrapper86_copies1329 a h).1
  have c42529 := (publicBatchWrapper86_copies1329 a h).2.1
  have c42530 := (publicBatchWrapper86_copies1329 a h).2.2.1
  have e_686_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_15
  simp only [← c42528, ← c42529, ← c42530] at e_686_15
  have hr := e_686_15
  linear_combination hr

theorem publicBatchWrapper86_f13379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 67) = a (.wire 83 63) * a (.virt 16706) := by
  have c42531 := (publicBatchWrapper86_copies1329 a h).2.2.2.1
  have c42532 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.1
  have c42533 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.1
  have e_686_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_16
  simp only [← c42531, ← c42532, ← c42533] at e_686_16
  have hr := e_686_16
  linear_combination hr

theorem publicBatchWrapper86_f13380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 71) = a (.wire 83 63) * a (.virt 16707) := by
  have c42534 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.1
  have c42535 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.1
  have c42536 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.1
  have e_686_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_17
  simp only [← c42534, ← c42535, ← c42536] at e_686_17
  have hr := e_686_17
  linear_combination hr

theorem publicBatchWrapper86_f13381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 75) = a (.wire 83 63) * a (.virt 16708) := by
  have c42537 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.1
  have c42538 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42539 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_18
  simp only [← c42537, ← c42538, ← c42539] at e_686_18
  have hr := e_686_18
  linear_combination hr

theorem publicBatchWrapper86_f13382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 79) = a (.wire 83 63) * a (.virt 16709) := by
  have c42540 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42541 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42542 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_19
  simp only [← c42540, ← c42541, ← c42542] at e_686_19
  have hr := e_686_19
  linear_combination hr

theorem publicBatchWrapper86_f13383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 3) = a (.wire 83 63) * a (.virt 16711) := by
  have c42543 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42544 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42545 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_0
  simp only [← c42543, ← c42544, ← c42545] at e_687_0
  have hr := e_687_0
  linear_combination hr

theorem publicBatchWrapper86_f13384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 7) = a (.wire 83 63) * a (.virt 16712) := by
  have c42546 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42547 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42548 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_1
  simp only [← c42546, ← c42547, ← c42548] at e_687_1
  have hr := e_687_1
  linear_combination hr

theorem publicBatchWrapper86_f13385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 11) = a (.wire 83 63) * a (.virt 16713) := by
  have c42549 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42550 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42551 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_2
  simp only [← c42549, ← c42550, ← c42551] at e_687_2
  have hr := e_687_2
  linear_combination hr

theorem publicBatchWrapper86_f13386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 15) = a (.wire 83 63) * a (.virt 16714) := by
  have c42552 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42553 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42554 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_3
  simp only [← c42552, ← c42553, ← c42554] at e_687_3
  have hr := e_687_3
  linear_combination hr

theorem publicBatchWrapper86_f13387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 19) = a (.wire 83 63) * a (.virt 16716) := by
  have c42555 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42556 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42557 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_4
  simp only [← c42555, ← c42556, ← c42557] at e_687_4
  have hr := e_687_4
  linear_combination hr

theorem publicBatchWrapper86_f13388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 23) = a (.wire 83 63) * a (.virt 16717) := by
  have c42558 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42559 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42560 := (publicBatchWrapper86_copies1330 a h).1
  have e_687_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_5
  simp only [← c42558, ← c42559, ← c42560] at e_687_5
  have hr := e_687_5
  linear_combination hr

theorem publicBatchWrapper86_f13389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 27) = a (.wire 83 63) * a (.virt 16718) := by
  have c42561 := (publicBatchWrapper86_copies1330 a h).2.1
  have c42562 := (publicBatchWrapper86_copies1330 a h).2.2.1
  have c42563 := (publicBatchWrapper86_copies1330 a h).2.2.2.1
  have e_687_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_6
  simp only [← c42561, ← c42562, ← c42563] at e_687_6
  have hr := e_687_6
  linear_combination hr

theorem publicBatchWrapper86_f13390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 31) = a (.wire 83 63) * a (.virt 16719) := by
  have c42564 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.1
  have c42565 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.1
  have c42566 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.1
  have e_687_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_7
  simp only [← c42564, ← c42565, ← c42566] at e_687_7
  have hr := e_687_7
  linear_combination hr

theorem publicBatchWrapper86_f13391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 35) = a (.wire 83 63) * a (.virt 16721) := by
  have c42567 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.1
  have c42568 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.1
  have c42569 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.1
  have e_687_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_8
  simp only [← c42567, ← c42568, ← c42569] at e_687_8
  have hr := e_687_8
  linear_combination hr

theorem publicBatchWrapper86_f13392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 39) = a (.wire 83 63) * a (.virt 16722) := by
  have c42570 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42571 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42572 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_9
  simp only [← c42570, ← c42571, ← c42572] at e_687_9
  have hr := e_687_9
  linear_combination hr

theorem publicBatchWrapper86_f13393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 43) = a (.wire 83 63) * a (.virt 16723) := by
  have c42573 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42574 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42575 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_10
  simp only [← c42573, ← c42574, ← c42575] at e_687_10
  have hr := e_687_10
  linear_combination hr

theorem publicBatchWrapper86_f13394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 47) = a (.wire 83 63) * a (.virt 16724) := by
  have c42576 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42577 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42578 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_11
  simp only [← c42576, ← c42577, ← c42578] at e_687_11
  have hr := e_687_11
  linear_combination hr

theorem publicBatchWrapper86_f13395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 51) = a (.wire 83 63) * a (.virt 16726) := by
  have c42579 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42580 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42581 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_12
  simp only [← c42579, ← c42580, ← c42581] at e_687_12
  have hr := e_687_12
  linear_combination hr

theorem publicBatchWrapper86_f13396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 55) = a (.wire 83 63) * a (.virt 16727) := by
  have c42582 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42583 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42584 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_13
  simp only [← c42582, ← c42583, ← c42584] at e_687_13
  have hr := e_687_13
  linear_combination hr

theorem publicBatchWrapper86_f13397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 59) = a (.wire 83 63) * a (.virt 16728) := by
  have c42585 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42586 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42587 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_14
  simp only [← c42585, ← c42586, ← c42587] at e_687_14
  have hr := e_687_14
  linear_combination hr

theorem publicBatchWrapper86_f13398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 63) = a (.wire 83 63) * a (.virt 16729) := by
  have c42588 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42589 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42590 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_15
  simp only [← c42588, ← c42589, ← c42590] at e_687_15
  have hr := e_687_15
  linear_combination hr

theorem publicBatchWrapper86_f13399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 67) = a (.wire 83 63) * a (.virt 16731) := by
  have c42591 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42592 := (publicBatchWrapper86_copies1331 a h).1
  have c42593 := (publicBatchWrapper86_copies1331 a h).2.1
  have e_687_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_16
  simp only [← c42591, ← c42592, ← c42593] at e_687_16
  have hr := e_687_16
  linear_combination hr

theorem publicBatchWrapper86_f13400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 71) = a (.wire 83 63) * a (.virt 16732) := by
  have c42594 := (publicBatchWrapper86_copies1331 a h).2.2.1
  have c42595 := (publicBatchWrapper86_copies1331 a h).2.2.2.1
  have c42596 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.1
  have e_687_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_17
  simp only [← c42594, ← c42595, ← c42596] at e_687_17
  have hr := e_687_17
  linear_combination hr

theorem publicBatchWrapper86_f13401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 75) = a (.wire 83 63) * a (.virt 16733) := by
  have c42597 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.1
  have c42598 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.1
  have c42599 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.1
  have e_687_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_18
  simp only [← c42597, ← c42598, ← c42599] at e_687_18
  have hr := e_687_18
  linear_combination hr

theorem publicBatchWrapper86_f13402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 79) = a (.wire 83 63) * a (.virt 16734) := by
  have c42600 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.1
  have c42601 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.1
  have c42602 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_687_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_19
  simp only [← c42600, ← c42601, ← c42602] at e_687_19
  have hr := e_687_19
  linear_combination hr

theorem publicBatchWrapper86_f13403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 3) = a (.wire 83 63) * a (.virt 16736) := by
  have c42603 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42604 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42605 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_0
  simp only [← c42603, ← c42604, ← c42605] at e_688_0
  have hr := e_688_0
  linear_combination hr

theorem publicBatchWrapper86_f13404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 7) = a (.wire 83 63) * a (.virt 16737) := by
  have c42606 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42607 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42608 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_1
  simp only [← c42606, ← c42607, ← c42608] at e_688_1
  have hr := e_688_1
  linear_combination hr

theorem publicBatchWrapper86_f13405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 11) = a (.wire 83 63) * a (.virt 16738) := by
  have c42609 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42610 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42611 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_2
  simp only [← c42609, ← c42610, ← c42611] at e_688_2
  have hr := e_688_2
  linear_combination hr

theorem publicBatchWrapper86_f13406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 15) = a (.wire 83 63) * a (.virt 16739) := by
  have c42612 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42613 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42614 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_3
  simp only [← c42612, ← c42613, ← c42614] at e_688_3
  have hr := e_688_3
  linear_combination hr

theorem publicBatchWrapper86_f13407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 19) = a (.wire 83 63) * a (.virt 16741) := by
  have c42615 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42616 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42617 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_4
  simp only [← c42615, ← c42616, ← c42617] at e_688_4
  have hr := e_688_4
  linear_combination hr

theorem publicBatchWrapper86_f13408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 23) = a (.wire 83 63) * a (.virt 16742) := by
  have c42618 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42619 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42620 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_5
  simp only [← c42618, ← c42619, ← c42620] at e_688_5
  have hr := e_688_5
  linear_combination hr

theorem publicBatchWrapper86_f13409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 27) = a (.wire 83 63) * a (.virt 16743) := by
  have c42621 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42622 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42623 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_688_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_6
  simp only [← c42621, ← c42622, ← c42623] at e_688_6
  have hr := e_688_6
  linear_combination hr

theorem publicBatchWrapper86_f13410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 31) = a (.wire 83 63) * a (.virt 16744) := by
  have c42624 := (publicBatchWrapper86_copies1332 a h).1
  have c42625 := (publicBatchWrapper86_copies1332 a h).2.1
  have c42626 := (publicBatchWrapper86_copies1332 a h).2.2.1
  have e_688_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_7
  simp only [← c42624, ← c42625, ← c42626] at e_688_7
  have hr := e_688_7
  linear_combination hr

theorem publicBatchWrapper86_f13411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 35) = a (.wire 83 63) * a (.virt 16746) := by
  have c42627 := (publicBatchWrapper86_copies1332 a h).2.2.2.1
  have c42628 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.1
  have c42629 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.1
  have e_688_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_8
  simp only [← c42627, ← c42628, ← c42629] at e_688_8
  have hr := e_688_8
  linear_combination hr

theorem publicBatchWrapper86_f13412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 39) = a (.wire 83 63) * a (.virt 16747) := by
  have c42630 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.1
  have c42631 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.1
  have c42632 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.1
  have e_688_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_9
  simp only [← c42630, ← c42631, ← c42632] at e_688_9
  have hr := e_688_9
  linear_combination hr

theorem publicBatchWrapper86_f13413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 43) = a (.wire 83 63) * a (.virt 16748) := by
  have c42633 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.1
  have c42634 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42635 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_10
  simp only [← c42633, ← c42634, ← c42635] at e_688_10
  have hr := e_688_10
  linear_combination hr

theorem publicBatchWrapper86_f13414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 47) = a (.wire 83 63) * a (.virt 16749) := by
  have c42636 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42637 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42638 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_11
  simp only [← c42636, ← c42637, ← c42638] at e_688_11
  have hr := e_688_11
  linear_combination hr

theorem publicBatchWrapper86_f13415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 51) = a (.wire 83 63) * a (.virt 16751) := by
  have c42639 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42640 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42641 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_12
  simp only [← c42639, ← c42640, ← c42641] at e_688_12
  have hr := e_688_12
  linear_combination hr

theorem publicBatchWrapper86_f13416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 55) = a (.wire 83 63) * a (.virt 16752) := by
  have c42642 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42643 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42644 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_13
  simp only [← c42642, ← c42643, ← c42644] at e_688_13
  have hr := e_688_13
  linear_combination hr

theorem publicBatchWrapper86_f13417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 59) = a (.wire 83 63) * a (.virt 16753) := by
  have c42645 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42646 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42647 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_14
  simp only [← c42645, ← c42646, ← c42647] at e_688_14
  have hr := e_688_14
  linear_combination hr

theorem publicBatchWrapper86_f13418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 63) = a (.wire 83 63) * a (.virt 16754) := by
  have c42648 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42649 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42650 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_15
  simp only [← c42648, ← c42649, ← c42650] at e_688_15
  have hr := e_688_15
  linear_combination hr

theorem publicBatchWrapper86_f13419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 67) = a (.wire 83 63) * a (.virt 16756) := by
  have c42651 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42652 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42653 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_16
  simp only [← c42651, ← c42652, ← c42653] at e_688_16
  have hr := e_688_16
  linear_combination hr

theorem publicBatchWrapper86_f13420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 71) = a (.wire 83 63) * a (.virt 16757) := by
  have c42654 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42655 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42656 := (publicBatchWrapper86_copies1333 a h).1
  have e_688_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_17
  simp only [← c42654, ← c42655, ← c42656] at e_688_17
  have hr := e_688_17
  linear_combination hr

theorem publicBatchWrapper86_f13421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 75) = a (.wire 83 63) * a (.virt 16758) := by
  have c42657 := (publicBatchWrapper86_copies1333 a h).2.1
  have c42658 := (publicBatchWrapper86_copies1333 a h).2.2.1
  have c42659 := (publicBatchWrapper86_copies1333 a h).2.2.2.1
  have e_688_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_18
  simp only [← c42657, ← c42658, ← c42659] at e_688_18
  have hr := e_688_18
  linear_combination hr

theorem publicBatchWrapper86_f13422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 79) = a (.wire 83 63) * a (.virt 16759) := by
  have c42660 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.1
  have c42661 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.1
  have c42662 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.1
  have e_688_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_19
  simp only [← c42660, ← c42661, ← c42662] at e_688_19
  have hr := e_688_19
  linear_combination hr

theorem publicBatchWrapper86_f13423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 3) = a (.wire 83 63) * a (.virt 16761) := by
  have c42663 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.1
  have c42664 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.1
  have c42665 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.1
  have e_689_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_0
  simp only [← c42663, ← c42664, ← c42665] at e_689_0
  have hr := e_689_0
  linear_combination hr

theorem publicBatchWrapper86_f13424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 7) = a (.wire 83 63) * a (.virt 16762) := by
  have c42666 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42667 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42668 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_1
  simp only [← c42666, ← c42667, ← c42668] at e_689_1
  have hr := e_689_1
  linear_combination hr

theorem publicBatchWrapper86_f13425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 11) = a (.wire 83 63) * a (.virt 16763) := by
  have c42669 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42670 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42671 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_2
  simp only [← c42669, ← c42670, ← c42671] at e_689_2
  have hr := e_689_2
  linear_combination hr

theorem publicBatchWrapper86_f13426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 15) = a (.wire 83 63) * a (.virt 16764) := by
  have c42672 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42673 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42674 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_3
  simp only [← c42672, ← c42673, ← c42674] at e_689_3
  have hr := e_689_3
  linear_combination hr

theorem publicBatchWrapper86_f13427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 19) = a (.wire 83 63) * a (.virt 16766) := by
  have c42675 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42676 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42677 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_4
  simp only [← c42675, ← c42676, ← c42677] at e_689_4
  have hr := e_689_4
  linear_combination hr

theorem publicBatchWrapper86_f13428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 23) = a (.wire 83 63) * a (.virt 16767) := by
  have c42678 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42679 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42680 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_5
  simp only [← c42678, ← c42679, ← c42680] at e_689_5
  have hr := e_689_5
  linear_combination hr

theorem publicBatchWrapper86_f13429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 27) = a (.wire 83 63) * a (.virt 16768) := by
  have c42681 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42682 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42683 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_6
  simp only [← c42681, ← c42682, ← c42683] at e_689_6
  have hr := e_689_6
  linear_combination hr

theorem publicBatchWrapper86_f13430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 31) = a (.wire 83 63) * a (.virt 16769) := by
  have c42684 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42685 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42686 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_7
  simp only [← c42684, ← c42685, ← c42686] at e_689_7
  have hr := e_689_7
  linear_combination hr

theorem publicBatchWrapper86_f13431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 35) = a (.wire 86 19) * a (.virt 16811) := by
  have c42687 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42688 := (publicBatchWrapper86_copies1334 a h).1
  have c42689 := (publicBatchWrapper86_copies1334 a h).2.1
  have e_689_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_8
  simp only [← c42687, ← c42688, ← c42689] at e_689_8
  have hr := e_689_8
  linear_combination hr

theorem publicBatchWrapper86_f13432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 39) = a (.wire 86 19) * a (.virt 16812) := by
  have c42690 := (publicBatchWrapper86_copies1334 a h).2.2.1
  have c42691 := (publicBatchWrapper86_copies1334 a h).2.2.2.1
  have c42692 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.1
  have e_689_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_9
  simp only [← c42690, ← c42691, ← c42692] at e_689_9
  have hr := e_689_9
  linear_combination hr

theorem publicBatchWrapper86_f13433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 43) = a (.wire 86 19) * a (.virt 16813) := by
  have c42693 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.1
  have c42694 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.1
  have c42695 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.1
  have e_689_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_10
  simp only [← c42693, ← c42694, ← c42695] at e_689_10
  have hr := e_689_10
  linear_combination hr

theorem publicBatchWrapper86_f13434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 47) = a (.wire 86 19) * a (.virt 16814) := by
  have c42696 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.1
  have c42697 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.1
  have c42698 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_689_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_11
  simp only [← c42696, ← c42697, ← c42698] at e_689_11
  have hr := e_689_11
  linear_combination hr

theorem publicBatchWrapper86_f13435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 51) = a (.wire 86 19) * a (.virt 16816) := by
  have c42699 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42700 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42701 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_12
  simp only [← c42699, ← c42700, ← c42701] at e_689_12
  have hr := e_689_12
  linear_combination hr

theorem publicBatchWrapper86_f13436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 55) = a (.wire 86 19) * a (.virt 16817) := by
  have c42702 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42703 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42704 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_13
  simp only [← c42702, ← c42703, ← c42704] at e_689_13
  have hr := e_689_13
  linear_combination hr

theorem publicBatchWrapper86_f13437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 59) = a (.wire 86 19) * a (.virt 16818) := by
  have c42705 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42706 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42707 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_14
  simp only [← c42705, ← c42706, ← c42707] at e_689_14
  have hr := e_689_14
  linear_combination hr

theorem publicBatchWrapper86_f13438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 63) = a (.wire 86 19) * a (.virt 16819) := by
  have c42708 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42709 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42710 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_15
  simp only [← c42708, ← c42709, ← c42710] at e_689_15
  have hr := e_689_15
  linear_combination hr

theorem publicBatchWrapper86_f13439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 67) = a (.wire 86 19) * a (.virt 16821) := by
  have c42711 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42712 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42713 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_16
  simp only [← c42711, ← c42712, ← c42713] at e_689_16
  have hr := e_689_16
  linear_combination hr

theorem publicBatchWrapper86_f13440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 71) = a (.wire 86 19) * a (.virt 16822) := by
  have c42714 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42715 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42716 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_17
  simp only [← c42714, ← c42715, ← c42716] at e_689_17
  have hr := e_689_17
  linear_combination hr

theorem publicBatchWrapper86_f13441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 75) = a (.wire 86 19) * a (.virt 16823) := by
  have c42717 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42718 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42719 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_689_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_18
  simp only [← c42717, ← c42718, ← c42719] at e_689_18
  have hr := e_689_18
  linear_combination hr

theorem publicBatchWrapper86_f13442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 79) = a (.wire 86 19) * a (.virt 16824) := by
  have c42720 := (publicBatchWrapper86_copies1335 a h).1
  have c42721 := (publicBatchWrapper86_copies1335 a h).2.1
  have c42722 := (publicBatchWrapper86_copies1335 a h).2.2.1
  have e_689_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_19
  simp only [← c42720, ← c42721, ← c42722] at e_689_19
  have hr := e_689_19
  linear_combination hr

theorem publicBatchWrapper86_f13443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 3) = a (.wire 86 19) * a (.virt 16826) := by
  have c42723 := (publicBatchWrapper86_copies1335 a h).2.2.2.1
  have c42724 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.1
  have c42725 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.1
  have e_690_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_0
  simp only [← c42723, ← c42724, ← c42725] at e_690_0
  have hr := e_690_0
  linear_combination hr

theorem publicBatchWrapper86_f13444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 7) = a (.wire 86 19) * a (.virt 16827) := by
  have c42726 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.1
  have c42727 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.1
  have c42728 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.1
  have e_690_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_1
  simp only [← c42726, ← c42727, ← c42728] at e_690_1
  have hr := e_690_1
  linear_combination hr

theorem publicBatchWrapper86_f13445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 11) = a (.wire 86 19) * a (.virt 16828) := by
  have c42729 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.1
  have c42730 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42731 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_2
  simp only [← c42729, ← c42730, ← c42731] at e_690_2
  have hr := e_690_2
  linear_combination hr

theorem publicBatchWrapper86_f13446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 15) = a (.wire 86 19) * a (.virt 16829) := by
  have c42732 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42733 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42734 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_3
  simp only [← c42732, ← c42733, ← c42734] at e_690_3
  have hr := e_690_3
  linear_combination hr

theorem publicBatchWrapper86_f13447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 19) = a (.wire 86 19) * a (.virt 16831) := by
  have c42735 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42736 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42737 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_4
  simp only [← c42735, ← c42736, ← c42737] at e_690_4
  have hr := e_690_4
  linear_combination hr

theorem publicBatchWrapper86_f13448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 23) = a (.wire 86 19) * a (.virt 16832) := by
  have c42738 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42739 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42740 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_5
  simp only [← c42738, ← c42739, ← c42740] at e_690_5
  have hr := e_690_5
  linear_combination hr

theorem publicBatchWrapper86_f13449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 27) = a (.wire 86 19) * a (.virt 16833) := by
  have c42741 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42742 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42743 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_6
  simp only [← c42741, ← c42742, ← c42743] at e_690_6
  have hr := e_690_6
  linear_combination hr

theorem publicBatchWrapper86_f13450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 31) = a (.wire 86 19) * a (.virt 16834) := by
  have c42744 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42745 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42746 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_7
  simp only [← c42744, ← c42745, ← c42746] at e_690_7
  have hr := e_690_7
  linear_combination hr

theorem publicBatchWrapper86_f13451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 35) = a (.wire 86 19) * a (.virt 16836) := by
  have c42747 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42748 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42749 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_8
  simp only [← c42747, ← c42748, ← c42749] at e_690_8
  have hr := e_690_8
  linear_combination hr

theorem publicBatchWrapper86_f13452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 39) = a (.wire 86 19) * a (.virt 16837) := by
  have c42750 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42751 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42752 := (publicBatchWrapper86_copies1336 a h).1
  have e_690_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_9
  simp only [← c42750, ← c42751, ← c42752] at e_690_9
  have hr := e_690_9
  linear_combination hr

theorem publicBatchWrapper86_f13453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 43) = a (.wire 86 19) * a (.virt 16838) := by
  have c42753 := (publicBatchWrapper86_copies1336 a h).2.1
  have c42754 := (publicBatchWrapper86_copies1336 a h).2.2.1
  have c42755 := (publicBatchWrapper86_copies1336 a h).2.2.2.1
  have e_690_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_10
  simp only [← c42753, ← c42754, ← c42755] at e_690_10
  have hr := e_690_10
  linear_combination hr

theorem publicBatchWrapper86_f13454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 47) = a (.wire 86 19) * a (.virt 16839) := by
  have c42756 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.1
  have c42757 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.1
  have c42758 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.1
  have e_690_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_11
  simp only [← c42756, ← c42757, ← c42758] at e_690_11
  have hr := e_690_11
  linear_combination hr

theorem publicBatchWrapper86_f13455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 51) = a (.wire 86 19) * a (.virt 16841) := by
  have c42759 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.1
  have c42760 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.1
  have c42761 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.1
  have e_690_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_12
  simp only [← c42759, ← c42760, ← c42761] at e_690_12
  have hr := e_690_12
  linear_combination hr

theorem publicBatchWrapper86_f13456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 55) = a (.wire 86 19) * a (.virt 16842) := by
  have c42762 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42763 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42764 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_13
  simp only [← c42762, ← c42763, ← c42764] at e_690_13
  have hr := e_690_13
  linear_combination hr

theorem publicBatchWrapper86_f13457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 59) = a (.wire 86 19) * a (.virt 16843) := by
  have c42765 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42766 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42767 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_14
  simp only [← c42765, ← c42766, ← c42767] at e_690_14
  have hr := e_690_14
  linear_combination hr

theorem publicBatchWrapper86_f13458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 63) = a (.wire 86 19) * a (.virt 16844) := by
  have c42768 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42769 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42770 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_15
  simp only [← c42768, ← c42769, ← c42770] at e_690_15
  have hr := e_690_15
  linear_combination hr

theorem publicBatchWrapper86_f13459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 67) = a (.wire 86 19) * a (.virt 16846) := by
  have c42771 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42772 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42773 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_16
  simp only [← c42771, ← c42772, ← c42773] at e_690_16
  have hr := e_690_16
  linear_combination hr

theorem publicBatchWrapper86_f13460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 71) = a (.wire 86 19) * a (.virt 16847) := by
  have c42774 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42775 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42776 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_17
  simp only [← c42774, ← c42775, ← c42776] at e_690_17
  have hr := e_690_17
  linear_combination hr

theorem publicBatchWrapper86_f13461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 75) = a (.wire 86 19) * a (.virt 16848) := by
  have c42777 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42778 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42779 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_18
  simp only [← c42777, ← c42778, ← c42779] at e_690_18
  have hr := e_690_18
  linear_combination hr

theorem publicBatchWrapper86_f13462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 79) = a (.wire 86 19) * a (.virt 16849) := by
  have c42780 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42781 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42782 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_19
  simp only [← c42780, ← c42781, ← c42782] at e_690_19
  have hr := e_690_19
  linear_combination hr

theorem publicBatchWrapper86_f13463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 3) = a (.wire 86 19) * a (.virt 16851) := by
  have c42783 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42784 := (publicBatchWrapper86_copies1337 a h).1
  have c42785 := (publicBatchWrapper86_copies1337 a h).2.1
  have e_691_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_0
  simp only [← c42783, ← c42784, ← c42785] at e_691_0
  have hr := e_691_0
  linear_combination hr

theorem publicBatchWrapper86_f13464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 7) = a (.wire 86 19) * a (.virt 16852) := by
  have c42786 := (publicBatchWrapper86_copies1337 a h).2.2.1
  have c42787 := (publicBatchWrapper86_copies1337 a h).2.2.2.1
  have c42788 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.1
  have e_691_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_1
  simp only [← c42786, ← c42787, ← c42788] at e_691_1
  have hr := e_691_1
  linear_combination hr

theorem publicBatchWrapper86_f13465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 11) = a (.wire 86 19) * a (.virt 16853) := by
  have c42789 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.1
  have c42790 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.1
  have c42791 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.1
  have e_691_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_2
  simp only [← c42789, ← c42790, ← c42791] at e_691_2
  have hr := e_691_2
  linear_combination hr

theorem publicBatchWrapper86_f13466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 15) = a (.wire 86 19) * a (.virt 16854) := by
  have c42792 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.1
  have c42793 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.1
  have c42794 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_691_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_3
  simp only [← c42792, ← c42793, ← c42794] at e_691_3
  have hr := e_691_3
  linear_combination hr

theorem publicBatchWrapper86_f13467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 19) = a (.wire 86 19) * a (.virt 16856) := by
  have c42795 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42796 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42797 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_4
  simp only [← c42795, ← c42796, ← c42797] at e_691_4
  have hr := e_691_4
  linear_combination hr

theorem publicBatchWrapper86_f13468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 23) = a (.wire 86 19) * a (.virt 16857) := by
  have c42798 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42799 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42800 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_5
  simp only [← c42798, ← c42799, ← c42800] at e_691_5
  have hr := e_691_5
  linear_combination hr

theorem publicBatchWrapper86_f13469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 27) = a (.wire 86 19) * a (.virt 16858) := by
  have c42801 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42802 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42803 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_6
  simp only [← c42801, ← c42802, ← c42803] at e_691_6
  have hr := e_691_6
  linear_combination hr

theorem publicBatchWrapper86_f13470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 31) = a (.wire 86 19) * a (.virt 16859) := by
  have c42804 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42805 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42806 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_7
  simp only [← c42804, ← c42805, ← c42806] at e_691_7
  have hr := e_691_7
  linear_combination hr

theorem publicBatchWrapper86_f13471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 35) = a (.wire 86 19) * a (.virt 16861) := by
  have c42807 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42808 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42809 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_8
  simp only [← c42807, ← c42808, ← c42809] at e_691_8
  have hr := e_691_8
  linear_combination hr

theorem publicBatchWrapper86_f13472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 39) = a (.wire 86 19) * a (.virt 16862) := by
  have c42810 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42811 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42812 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_9
  simp only [← c42810, ← c42811, ← c42812] at e_691_9
  have hr := e_691_9
  linear_combination hr

theorem publicBatchWrapper86_f13473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 43) = a (.wire 86 19) * a (.virt 16863) := by
  have c42813 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42814 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42815 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_691_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_10
  simp only [← c42813, ← c42814, ← c42815] at e_691_10
  have hr := e_691_10
  linear_combination hr

theorem publicBatchWrapper86_f13474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 47) = a (.wire 86 19) * a (.virt 16864) := by
  have c42816 := (publicBatchWrapper86_copies1338 a h).1
  have c42817 := (publicBatchWrapper86_copies1338 a h).2.1
  have c42818 := (publicBatchWrapper86_copies1338 a h).2.2.1
  have e_691_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_11
  simp only [← c42816, ← c42817, ← c42818] at e_691_11
  have hr := e_691_11
  linear_combination hr

theorem publicBatchWrapper86_f13475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 51) = a (.wire 86 19) * a (.virt 16866) := by
  have c42819 := (publicBatchWrapper86_copies1338 a h).2.2.2.1
  have c42820 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.1
  have c42821 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.1
  have e_691_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_12
  simp only [← c42819, ← c42820, ← c42821] at e_691_12
  have hr := e_691_12
  linear_combination hr

theorem publicBatchWrapper86_f13476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 55) = a (.wire 86 19) * a (.virt 16867) := by
  have c42822 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.1
  have c42823 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.1
  have c42824 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.1
  have e_691_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_13
  simp only [← c42822, ← c42823, ← c42824] at e_691_13
  have hr := e_691_13
  linear_combination hr

theorem publicBatchWrapper86_f13477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 59) = a (.wire 86 19) * a (.virt 16868) := by
  have c42825 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.1
  have c42826 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42827 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_14
  simp only [← c42825, ← c42826, ← c42827] at e_691_14
  have hr := e_691_14
  linear_combination hr

theorem publicBatchWrapper86_f13478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 63) = a (.wire 86 19) * a (.virt 16869) := by
  have c42828 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42829 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42830 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_15
  simp only [← c42828, ← c42829, ← c42830] at e_691_15
  have hr := e_691_15
  linear_combination hr

theorem publicBatchWrapper86_f13479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 67) = a (.wire 86 19) * a (.virt 16871) := by
  have c42831 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42832 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42833 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_16
  simp only [← c42831, ← c42832, ← c42833] at e_691_16
  have hr := e_691_16
  linear_combination hr

theorem publicBatchWrapper86_f13480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 71) = a (.wire 86 19) * a (.virt 16872) := by
  have c42834 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42835 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42836 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_17
  simp only [← c42834, ← c42835, ← c42836] at e_691_17
  have hr := e_691_17
  linear_combination hr

theorem publicBatchWrapper86_f13481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 75) = a (.wire 86 19) * a (.virt 16873) := by
  have c42837 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42838 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42839 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_18
  simp only [← c42837, ← c42838, ← c42839] at e_691_18
  have hr := e_691_18
  linear_combination hr

theorem publicBatchWrapper86_f13482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 79) = a (.wire 86 19) * a (.virt 16874) := by
  have c42840 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42841 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42842 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_19
  simp only [← c42840, ← c42841, ← c42842] at e_691_19
  have hr := e_691_19
  linear_combination hr

theorem publicBatchWrapper86_f13483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 3) = a (.wire 86 19) * a (.virt 16876) := by
  have c42843 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42844 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42845 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_0
  simp only [← c42843, ← c42844, ← c42845] at e_692_0
  have hr := e_692_0
  linear_combination hr

theorem publicBatchWrapper86_f13484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 7) = a (.wire 86 19) * a (.virt 16877) := by
  have c42846 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42847 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42848 := (publicBatchWrapper86_copies1339 a h).1
  have e_692_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_1
  simp only [← c42846, ← c42847, ← c42848] at e_692_1
  have hr := e_692_1
  linear_combination hr

theorem publicBatchWrapper86_f13485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 11) = a (.wire 86 19) * a (.virt 16878) := by
  have c42849 := (publicBatchWrapper86_copies1339 a h).2.1
  have c42850 := (publicBatchWrapper86_copies1339 a h).2.2.1
  have c42851 := (publicBatchWrapper86_copies1339 a h).2.2.2.1
  have e_692_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_2
  simp only [← c42849, ← c42850, ← c42851] at e_692_2
  have hr := e_692_2
  linear_combination hr

theorem publicBatchWrapper86_f13486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 15) = a (.wire 86 19) * a (.virt 16879) := by
  have c42852 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.1
  have c42853 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.1
  have c42854 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.1
  have e_692_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_3
  simp only [← c42852, ← c42853, ← c42854] at e_692_3
  have hr := e_692_3
  linear_combination hr

theorem publicBatchWrapper86_f13487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 19) = a (.wire 86 19) * a (.virt 16881) := by
  have c42855 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.1
  have c42856 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.1
  have c42857 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.1
  have e_692_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_4
  simp only [← c42855, ← c42856, ← c42857] at e_692_4
  have hr := e_692_4
  linear_combination hr

theorem publicBatchWrapper86_f13488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 23) = a (.wire 86 19) * a (.virt 16882) := by
  have c42858 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42859 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42860 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_5
  simp only [← c42858, ← c42859, ← c42860] at e_692_5
  have hr := e_692_5
  linear_combination hr

theorem publicBatchWrapper86_f13489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 27) = a (.wire 86 19) * a (.virt 16883) := by
  have c42861 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42862 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42863 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_6
  simp only [← c42861, ← c42862, ← c42863] at e_692_6
  have hr := e_692_6
  linear_combination hr

theorem publicBatchWrapper86_f13490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 31) = a (.wire 86 19) * a (.virt 16884) := by
  have c42864 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42865 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42866 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_7
  simp only [← c42864, ← c42865, ← c42866] at e_692_7
  have hr := e_692_7
  linear_combination hr

theorem publicBatchWrapper86_f13491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 35) = a (.wire 86 19) * a (.virt 16886) := by
  have c42867 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42868 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42869 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_8
  simp only [← c42867, ← c42868, ← c42869] at e_692_8
  have hr := e_692_8
  linear_combination hr

theorem publicBatchWrapper86_f13492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 39) = a (.wire 86 19) * a (.virt 16887) := by
  have c42870 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42871 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42872 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_9
  simp only [← c42870, ← c42871, ← c42872] at e_692_9
  have hr := e_692_9
  linear_combination hr

theorem publicBatchWrapper86_f13493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 43) = a (.wire 86 19) * a (.virt 16888) := by
  have c42873 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42874 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42875 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_10
  simp only [← c42873, ← c42874, ← c42875] at e_692_10
  have hr := e_692_10
  linear_combination hr

theorem publicBatchWrapper86_f13494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 47) = a (.wire 86 19) * a (.virt 16889) := by
  have c42876 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42877 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42878 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_11
  simp only [← c42876, ← c42877, ← c42878] at e_692_11
  have hr := e_692_11
  linear_combination hr

theorem publicBatchWrapper86_f13495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 51) = a (.wire 86 19) * a (.virt 16891) := by
  have c42879 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42880 := (publicBatchWrapper86_copies1340 a h).1
  have c42881 := (publicBatchWrapper86_copies1340 a h).2.1
  have e_692_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_12
  simp only [← c42879, ← c42880, ← c42881] at e_692_12
  have hr := e_692_12
  linear_combination hr

theorem publicBatchWrapper86_f13496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 55) = a (.wire 86 19) * a (.virt 16892) := by
  have c42882 := (publicBatchWrapper86_copies1340 a h).2.2.1
  have c42883 := (publicBatchWrapper86_copies1340 a h).2.2.2.1
  have c42884 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.1
  have e_692_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_13
  simp only [← c42882, ← c42883, ← c42884] at e_692_13
  have hr := e_692_13
  linear_combination hr

theorem publicBatchWrapper86_f13497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 59) = a (.wire 86 19) * a (.virt 16893) := by
  have c42885 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.1
  have c42886 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.1
  have c42887 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.1
  have e_692_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_14
  simp only [← c42885, ← c42886, ← c42887] at e_692_14
  have hr := e_692_14
  linear_combination hr

theorem publicBatchWrapper86_f13498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 63) = a (.wire 86 19) * a (.virt 16894) := by
  have c42888 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.1
  have c42889 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.1
  have c42890 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_692_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_15
  simp only [← c42888, ← c42889, ← c42890] at e_692_15
  have hr := e_692_15
  linear_combination hr

theorem publicBatchWrapper86_f13499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 67) = a (.wire 86 19) * a (.virt 16896) := by
  have c42891 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42892 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42893 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_16
  simp only [← c42891, ← c42892, ← c42893] at e_692_16
  have hr := e_692_16
  linear_combination hr

theorem publicBatchWrapper86_f13500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 71) = a (.wire 86 19) * a (.virt 16897) := by
  have c42894 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42895 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42896 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_17
  simp only [← c42894, ← c42895, ← c42896] at e_692_17
  have hr := e_692_17
  linear_combination hr

theorem publicBatchWrapper86_f13501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 75) = a (.wire 86 19) * a (.virt 16898) := by
  have c42897 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42898 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42899 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_18
  simp only [← c42897, ← c42898, ← c42899] at e_692_18
  have hr := e_692_18
  linear_combination hr

theorem publicBatchWrapper86_f13502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 79) = a (.wire 86 19) * a (.virt 16899) := by
  have c42900 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42901 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42902 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_19
  simp only [← c42900, ← c42901, ← c42902] at e_692_19
  have hr := e_692_19
  linear_combination hr

theorem publicBatchWrapper86_f13503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 3) = a (.wire 86 19) * a (.virt 16901) := by
  have c42903 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42904 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42905 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_0
  simp only [← c42903, ← c42904, ← c42905] at e_693_0
  have hr := e_693_0
  linear_combination hr

theorem publicBatchWrapper86_f13504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 7) = a (.wire 86 19) * a (.virt 16902) := by
  have c42906 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42907 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42908 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_1
  simp only [← c42906, ← c42907, ← c42908] at e_693_1
  have hr := e_693_1
  linear_combination hr

theorem publicBatchWrapper86_f13505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 11) = a (.wire 86 19) * a (.virt 16903) := by
  have c42909 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42910 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42911 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_693_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_2
  simp only [← c42909, ← c42910, ← c42911] at e_693_2
  have hr := e_693_2
  linear_combination hr

theorem publicBatchWrapper86_f13506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 15) = a (.wire 86 19) * a (.virt 16904) := by
  have c42912 := (publicBatchWrapper86_copies1341 a h).1
  have c42913 := (publicBatchWrapper86_copies1341 a h).2.1
  have c42914 := (publicBatchWrapper86_copies1341 a h).2.2.1
  have e_693_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_3
  simp only [← c42912, ← c42913, ← c42914] at e_693_3
  have hr := e_693_3
  linear_combination hr

theorem publicBatchWrapper86_f13507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 19) = a (.wire 86 19) * a (.virt 16906) := by
  have c42915 := (publicBatchWrapper86_copies1341 a h).2.2.2.1
  have c42916 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.1
  have c42917 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.1
  have e_693_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_4
  simp only [← c42915, ← c42916, ← c42917] at e_693_4
  have hr := e_693_4
  linear_combination hr

theorem publicBatchWrapper86_f13508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 23) = a (.wire 86 19) * a (.virt 16907) := by
  have c42918 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.1
  have c42919 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.1
  have c42920 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.1
  have e_693_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_5
  simp only [← c42918, ← c42919, ← c42920] at e_693_5
  have hr := e_693_5
  linear_combination hr

theorem publicBatchWrapper86_f13509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 27) = a (.wire 86 19) * a (.virt 16908) := by
  have c42921 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.1
  have c42922 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42923 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_6
  simp only [← c42921, ← c42922, ← c42923] at e_693_6
  have hr := e_693_6
  linear_combination hr

theorem publicBatchWrapper86_f13510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 31) = a (.wire 86 19) * a (.virt 16909) := by
  have c42924 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42925 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42926 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_7
  simp only [← c42924, ← c42925, ← c42926] at e_693_7
  have hr := e_693_7
  linear_combination hr

theorem publicBatchWrapper86_f13511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 35) = a (.wire 86 19) * a (.virt 16911) := by
  have c42927 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42928 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42929 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_8
  simp only [← c42927, ← c42928, ← c42929] at e_693_8
  have hr := e_693_8
  linear_combination hr

theorem publicBatchWrapper86_f13512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 39) = a (.wire 86 19) * a (.virt 16912) := by
  have c42930 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42931 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42932 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_9
  simp only [← c42930, ← c42931, ← c42932] at e_693_9
  have hr := e_693_9
  linear_combination hr

theorem publicBatchWrapper86_f13513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 43) = a (.wire 86 19) * a (.virt 16913) := by
  have c42933 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42934 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42935 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_10
  simp only [← c42933, ← c42934, ← c42935] at e_693_10
  have hr := e_693_10
  linear_combination hr

theorem publicBatchWrapper86_f13514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 47) = a (.wire 86 19) * a (.virt 16914) := by
  have c42936 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42937 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42938 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_11
  simp only [← c42936, ← c42937, ← c42938] at e_693_11
  have hr := e_693_11
  linear_combination hr

theorem publicBatchWrapper86_f13515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 51) = a (.wire 86 19) * a (.virt 16916) := by
  have c42939 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42940 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42941 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_12
  simp only [← c42939, ← c42940, ← c42941] at e_693_12
  have hr := e_693_12
  linear_combination hr

theorem publicBatchWrapper86_f13516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 55) = a (.wire 86 19) * a (.virt 16917) := by
  have c42942 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42943 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42944 := (publicBatchWrapper86_copies1342 a h).1
  have e_693_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_13
  simp only [← c42942, ← c42943, ← c42944] at e_693_13
  have hr := e_693_13
  linear_combination hr

theorem publicBatchWrapper86_f13517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 59) = a (.wire 86 19) * a (.virt 16918) := by
  have c42945 := (publicBatchWrapper86_copies1342 a h).2.1
  have c42946 := (publicBatchWrapper86_copies1342 a h).2.2.1
  have c42947 := (publicBatchWrapper86_copies1342 a h).2.2.2.1
  have e_693_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_14
  simp only [← c42945, ← c42946, ← c42947] at e_693_14
  have hr := e_693_14
  linear_combination hr

theorem publicBatchWrapper86_f13518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 63) = a (.wire 86 19) * a (.virt 16919) := by
  have c42948 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.1
  have c42949 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.1
  have c42950 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.1
  have e_693_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_15
  simp only [← c42948, ← c42949, ← c42950] at e_693_15
  have hr := e_693_15
  linear_combination hr

theorem publicBatchWrapper86_f13519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 67) = a (.wire 86 19) * a (.virt 16921) := by
  have c42951 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.1
  have c42952 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.1
  have c42953 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.1
  have e_693_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_16
  simp only [← c42951, ← c42952, ← c42953] at e_693_16
  have hr := e_693_16
  linear_combination hr

theorem publicBatchWrapper86_f13520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 71) = a (.wire 86 19) * a (.virt 16922) := by
  have c42954 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42955 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42956 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_17
  simp only [← c42954, ← c42955, ← c42956] at e_693_17
  have hr := e_693_17
  linear_combination hr

theorem publicBatchWrapper86_f13521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 75) = a (.wire 86 19) * a (.virt 16923) := by
  have c42957 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42958 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42959 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_18
  simp only [← c42957, ← c42958, ← c42959] at e_693_18
  have hr := e_693_18
  linear_combination hr

theorem publicBatchWrapper86_f13522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 79) = a (.wire 86 19) * a (.virt 16924) := by
  have c42960 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42961 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42962 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_19
  simp only [← c42960, ← c42961, ← c42962] at e_693_19
  have hr := e_693_19
  linear_combination hr

theorem publicBatchWrapper86_f13523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 3) = a (.wire 86 19) * a (.virt 16926) := by
  have c42963 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42964 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42965 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_0
  simp only [← c42963, ← c42964, ← c42965] at e_694_0
  have hr := e_694_0
  linear_combination hr

theorem publicBatchWrapper86_f13524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 7) = a (.wire 86 19) * a (.virt 16927) := by
  have c42966 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42967 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42968 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_1
  simp only [← c42966, ← c42967, ← c42968] at e_694_1
  have hr := e_694_1
  linear_combination hr

theorem publicBatchWrapper86_f13525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 11) = a (.wire 86 19) * a (.virt 16928) := by
  have c42969 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42970 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42971 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_2
  simp only [← c42969, ← c42970, ← c42971] at e_694_2
  have hr := e_694_2
  linear_combination hr

theorem publicBatchWrapper86_f13526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 15) = a (.wire 86 19) * a (.virt 16929) := by
  have c42972 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42973 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42974 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_3
  simp only [← c42972, ← c42973, ← c42974] at e_694_3
  have hr := e_694_3
  linear_combination hr

theorem publicBatchWrapper86_f13527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 19) = a (.wire 86 19) * a (.virt 16931) := by
  have c42975 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42976 := (publicBatchWrapper86_copies1343 a h).1
  have c42977 := (publicBatchWrapper86_copies1343 a h).2.1
  have e_694_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_4
  simp only [← c42975, ← c42976, ← c42977] at e_694_4
  have hr := e_694_4
  linear_combination hr

theorem publicBatchWrapper86_f13528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 23) = a (.wire 86 19) * a (.virt 16932) := by
  have c42978 := (publicBatchWrapper86_copies1343 a h).2.2.1
  have c42979 := (publicBatchWrapper86_copies1343 a h).2.2.2.1
  have c42980 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.1
  have e_694_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_5
  simp only [← c42978, ← c42979, ← c42980] at e_694_5
  have hr := e_694_5
  linear_combination hr

theorem publicBatchWrapper86_f13529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 27) = a (.wire 86 19) * a (.virt 16933) := by
  have c42981 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.1
  have c42982 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.1
  have c42983 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.1
  have e_694_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_6
  simp only [← c42981, ← c42982, ← c42983] at e_694_6
  have hr := e_694_6
  linear_combination hr

theorem publicBatchWrapper86_f13530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 31) = a (.wire 86 19) * a (.virt 16934) := by
  have c42984 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.1
  have c42985 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.1
  have c42986 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_694_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_7
  simp only [← c42984, ← c42985, ← c42986] at e_694_7
  have hr := e_694_7
  linear_combination hr

theorem publicBatchWrapper86_f13531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 35) = a (.wire 86 19) * a (.virt 16936) := by
  have c42987 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42988 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42989 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_8
  simp only [← c42987, ← c42988, ← c42989] at e_694_8
  have hr := e_694_8
  linear_combination hr

theorem publicBatchWrapper86_f13532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 39) = a (.wire 86 19) * a (.virt 16937) := by
  have c42990 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42991 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42992 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_9
  simp only [← c42990, ← c42991, ← c42992] at e_694_9
  have hr := e_694_9
  linear_combination hr

theorem publicBatchWrapper86_f13533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 43) = a (.wire 86 19) * a (.virt 16938) := by
  have c42993 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42994 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42995 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_10
  simp only [← c42993, ← c42994, ← c42995] at e_694_10
  have hr := e_694_10
  linear_combination hr

theorem publicBatchWrapper86_f13534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 47) = a (.wire 86 19) * a (.virt 16939) := by
  have c42996 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42997 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42998 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_11
  simp only [← c42996, ← c42997, ← c42998] at e_694_11
  have hr := e_694_11
  linear_combination hr

theorem publicBatchWrapper86_f13535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 51) = a (.wire 86 19) * a (.virt 16941) := by
  have c42999 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43000 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43001 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_12
  simp only [← c42999, ← c43000, ← c43001] at e_694_12
  have hr := e_694_12
  linear_combination hr

theorem publicBatchWrapper86_f13536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 55) = a (.wire 86 19) * a (.virt 16942) := by
  have c43002 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43003 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43004 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_13
  simp only [← c43002, ← c43003, ← c43004] at e_694_13
  have hr := e_694_13
  linear_combination hr

theorem publicBatchWrapper86_f13537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 59) = a (.wire 86 19) * a (.virt 16943) := by
  have c43005 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43006 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43007 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_694_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_14
  simp only [← c43005, ← c43006, ← c43007] at e_694_14
  have hr := e_694_14
  linear_combination hr

theorem publicBatchWrapper86_f13538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 63) = a (.wire 86 19) * a (.virt 16944) := by
  have c43008 := (publicBatchWrapper86_copies1344 a h).1
  have c43009 := (publicBatchWrapper86_copies1344 a h).2.1
  have c43010 := (publicBatchWrapper86_copies1344 a h).2.2.1
  have e_694_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_15
  simp only [← c43008, ← c43009, ← c43010] at e_694_15
  have hr := e_694_15
  linear_combination hr

theorem publicBatchWrapper86_f13539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 67) = a (.wire 86 19) * a (.virt 16946) := by
  have c43011 := (publicBatchWrapper86_copies1344 a h).2.2.2.1
  have c43012 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.1
  have c43013 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.1
  have e_694_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_16
  simp only [← c43011, ← c43012, ← c43013] at e_694_16
  have hr := e_694_16
  linear_combination hr

theorem publicBatchWrapper86_f13540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 71) = a (.wire 86 19) * a (.virt 16947) := by
  have c43014 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.1
  have c43015 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.1
  have c43016 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.1
  have e_694_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_17
  simp only [← c43014, ← c43015, ← c43016] at e_694_17
  have hr := e_694_17
  linear_combination hr

theorem publicBatchWrapper86_f13541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 75) = a (.wire 86 19) * a (.virt 16948) := by
  have c43017 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.1
  have c43018 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43019 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_18
  simp only [← c43017, ← c43018, ← c43019] at e_694_18
  have hr := e_694_18
  linear_combination hr

theorem publicBatchWrapper86_f13542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 79) = a (.wire 86 19) * a (.virt 16949) := by
  have c43020 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43021 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43022 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_19
  simp only [← c43020, ← c43021, ← c43022] at e_694_19
  have hr := e_694_19
  linear_combination hr

theorem publicBatchWrapper86_f13543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 3) = a (.wire 86 19) * a (.virt 16951) := by
  have c43023 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43024 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43025 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_0
  simp only [← c43023, ← c43024, ← c43025] at e_695_0
  have hr := e_695_0
  linear_combination hr

theorem publicBatchWrapper86_f13544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 7) = a (.wire 86 19) * a (.virt 16952) := by
  have c43026 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43027 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43028 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_1
  simp only [← c43026, ← c43027, ← c43028] at e_695_1
  have hr := e_695_1
  linear_combination hr

theorem publicBatchWrapper86_f13545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 11) = a (.wire 86 19) * a (.virt 16953) := by
  have c43029 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43030 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43031 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_2
  simp only [← c43029, ← c43030, ← c43031] at e_695_2
  have hr := e_695_2
  linear_combination hr

theorem publicBatchWrapper86_f13546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 15) = a (.wire 86 19) * a (.virt 16954) := by
  have c43032 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43033 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43034 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_3
  simp only [← c43032, ← c43033, ← c43034] at e_695_3
  have hr := e_695_3
  linear_combination hr

theorem publicBatchWrapper86_f13547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 19) = a (.wire 86 19) * a (.virt 16956) := by
  have c43035 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43036 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43037 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_4
  simp only [← c43035, ← c43036, ← c43037] at e_695_4
  have hr := e_695_4
  linear_combination hr

theorem publicBatchWrapper86_f13548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 23) = a (.wire 86 19) * a (.virt 16957) := by
  have c43038 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43039 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43040 := (publicBatchWrapper86_copies1345 a h).1
  have e_695_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_5
  simp only [← c43038, ← c43039, ← c43040] at e_695_5
  have hr := e_695_5
  linear_combination hr

theorem publicBatchWrapper86_f13549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 27) = a (.wire 86 19) * a (.virt 16958) := by
  have c43041 := (publicBatchWrapper86_copies1345 a h).2.1
  have c43042 := (publicBatchWrapper86_copies1345 a h).2.2.1
  have c43043 := (publicBatchWrapper86_copies1345 a h).2.2.2.1
  have e_695_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_6
  simp only [← c43041, ← c43042, ← c43043] at e_695_6
  have hr := e_695_6
  linear_combination hr

theorem publicBatchWrapper86_f13550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 31) = a (.wire 86 19) * a (.virt 16959) := by
  have c43044 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.1
  have c43045 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.1
  have c43046 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.1
  have e_695_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_7
  simp only [← c43044, ← c43045, ← c43046] at e_695_7
  have hr := e_695_7
  linear_combination hr

theorem publicBatchWrapper86_f13551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 35) = a (.wire 86 19) * a (.virt 16961) := by
  have c43047 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.1
  have c43048 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.1
  have c43049 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.1
  have e_695_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_8
  simp only [← c43047, ← c43048, ← c43049] at e_695_8
  have hr := e_695_8
  linear_combination hr

theorem publicBatchWrapper86_f13552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 39) = a (.wire 86 19) * a (.virt 16962) := by
  have c43050 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43051 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43052 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_9
  simp only [← c43050, ← c43051, ← c43052] at e_695_9
  have hr := e_695_9
  linear_combination hr

theorem publicBatchWrapper86_f13553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 43) = a (.wire 86 19) * a (.virt 16963) := by
  have c43053 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43054 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43055 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_10
  simp only [← c43053, ← c43054, ← c43055] at e_695_10
  have hr := e_695_10
  linear_combination hr

theorem publicBatchWrapper86_f13554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 47) = a (.wire 86 19) * a (.virt 16964) := by
  have c43056 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43057 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43058 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_11
  simp only [← c43056, ← c43057, ← c43058] at e_695_11
  have hr := e_695_11
  linear_combination hr

theorem publicBatchWrapper86_f13555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 51) = a (.wire 86 19) * a (.virt 16966) := by
  have c43059 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43060 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43061 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_12
  simp only [← c43059, ← c43060, ← c43061] at e_695_12
  have hr := e_695_12
  linear_combination hr

theorem publicBatchWrapper86_f13556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 55) = a (.wire 86 19) * a (.virt 16967) := by
  have c43062 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43063 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43064 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_13
  simp only [← c43062, ← c43063, ← c43064] at e_695_13
  have hr := e_695_13
  linear_combination hr

theorem publicBatchWrapper86_f13557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 59) = a (.wire 86 19) * a (.virt 16968) := by
  have c43065 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43066 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43067 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_14
  simp only [← c43065, ← c43066, ← c43067] at e_695_14
  have hr := e_695_14
  linear_combination hr

theorem publicBatchWrapper86_f13558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 63) = a (.wire 86 19) * a (.virt 16969) := by
  have c43068 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43069 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43070 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_15
  simp only [← c43068, ← c43069, ← c43070] at e_695_15
  have hr := e_695_15
  linear_combination hr

theorem publicBatchWrapper86_f13559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 67) = a (.wire 86 55) * a (.virt 17011) := by
  have c43071 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43072 := (publicBatchWrapper86_copies1346 a h).1
  have c43073 := (publicBatchWrapper86_copies1346 a h).2.1
  have e_695_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_16
  simp only [← c43071, ← c43072, ← c43073] at e_695_16
  have hr := e_695_16
  linear_combination hr

theorem publicBatchWrapper86_f13560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 71) = a (.wire 86 55) * a (.virt 17012) := by
  have c43074 := (publicBatchWrapper86_copies1346 a h).2.2.1
  have c43075 := (publicBatchWrapper86_copies1346 a h).2.2.2.1
  have c43076 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.1
  have e_695_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_17
  simp only [← c43074, ← c43075, ← c43076] at e_695_17
  have hr := e_695_17
  linear_combination hr

theorem publicBatchWrapper86_f13561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 75) = a (.wire 86 55) * a (.virt 17013) := by
  have c43077 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.1
  have c43078 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.1
  have c43079 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.1
  have e_695_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_18
  simp only [← c43077, ← c43078, ← c43079] at e_695_18
  have hr := e_695_18
  linear_combination hr

theorem publicBatchWrapper86_f13562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 79) = a (.wire 86 55) * a (.virt 17014) := by
  have c43080 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.1
  have c43081 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.1
  have c43082 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_695_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_19
  simp only [← c43080, ← c43081, ← c43082] at e_695_19
  have hr := e_695_19
  linear_combination hr

theorem publicBatchWrapper86_f13563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 3) = a (.wire 86 55) * a (.virt 17016) := by
  have c43083 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43084 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43085 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_0
  simp only [← c43083, ← c43084, ← c43085] at e_696_0
  have hr := e_696_0
  linear_combination hr

theorem publicBatchWrapper86_f13564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 7) = a (.wire 86 55) * a (.virt 17017) := by
  have c43086 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43087 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43088 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_1
  simp only [← c43086, ← c43087, ← c43088] at e_696_1
  have hr := e_696_1
  linear_combination hr

theorem publicBatchWrapper86_f13565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 11) = a (.wire 86 55) * a (.virt 17018) := by
  have c43089 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43090 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43091 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_2
  simp only [← c43089, ← c43090, ← c43091] at e_696_2
  have hr := e_696_2
  linear_combination hr

theorem publicBatchWrapper86_f13566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 15) = a (.wire 86 55) * a (.virt 17019) := by
  have c43092 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43093 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43094 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_3
  simp only [← c43092, ← c43093, ← c43094] at e_696_3
  have hr := e_696_3
  linear_combination hr

theorem publicBatchWrapper86_f13567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 19) = a (.wire 86 55) * a (.virt 17021) := by
  have c43095 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43096 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43097 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_4
  simp only [← c43095, ← c43096, ← c43097] at e_696_4
  have hr := e_696_4
  linear_combination hr

theorem publicBatchWrapper86_f13568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 23) = a (.wire 86 55) * a (.virt 17022) := by
  have c43098 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43099 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43100 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_5
  simp only [← c43098, ← c43099, ← c43100] at e_696_5
  have hr := e_696_5
  linear_combination hr

theorem publicBatchWrapper86_f13569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 27) = a (.wire 86 55) * a (.virt 17023) := by
  have c43101 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43102 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43103 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_696_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_6
  simp only [← c43101, ← c43102, ← c43103] at e_696_6
  have hr := e_696_6
  linear_combination hr

theorem publicBatchWrapper86_f13570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 31) = a (.wire 86 55) * a (.virt 17024) := by
  have c43104 := (publicBatchWrapper86_copies1347 a h).1
  have c43105 := (publicBatchWrapper86_copies1347 a h).2.1
  have c43106 := (publicBatchWrapper86_copies1347 a h).2.2.1
  have e_696_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_7
  simp only [← c43104, ← c43105, ← c43106] at e_696_7
  have hr := e_696_7
  linear_combination hr

theorem publicBatchWrapper86_f13571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 35) = a (.wire 86 55) * a (.virt 17026) := by
  have c43107 := (publicBatchWrapper86_copies1347 a h).2.2.2.1
  have c43108 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.1
  have c43109 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.1
  have e_696_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_8
  simp only [← c43107, ← c43108, ← c43109] at e_696_8
  have hr := e_696_8
  linear_combination hr

theorem publicBatchWrapper86_f13572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 39) = a (.wire 86 55) * a (.virt 17027) := by
  have c43110 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.1
  have c43111 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.1
  have c43112 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.1
  have e_696_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_9
  simp only [← c43110, ← c43111, ← c43112] at e_696_9
  have hr := e_696_9
  linear_combination hr

theorem publicBatchWrapper86_f13573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 43) = a (.wire 86 55) * a (.virt 17028) := by
  have c43113 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.1
  have c43114 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43115 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_10
  simp only [← c43113, ← c43114, ← c43115] at e_696_10
  have hr := e_696_10
  linear_combination hr

theorem publicBatchWrapper86_f13574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 47) = a (.wire 86 55) * a (.virt 17029) := by
  have c43116 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43117 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43118 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_11
  simp only [← c43116, ← c43117, ← c43118] at e_696_11
  have hr := e_696_11
  linear_combination hr

theorem publicBatchWrapper86_f13575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 51) = a (.wire 86 55) * a (.virt 17031) := by
  have c43119 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43120 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43121 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_12
  simp only [← c43119, ← c43120, ← c43121] at e_696_12
  have hr := e_696_12
  linear_combination hr

theorem publicBatchWrapper86_f13576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 55) = a (.wire 86 55) * a (.virt 17032) := by
  have c43122 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43123 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43124 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_13
  simp only [← c43122, ← c43123, ← c43124] at e_696_13
  have hr := e_696_13
  linear_combination hr

theorem publicBatchWrapper86_f13577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 59) = a (.wire 86 55) * a (.virt 17033) := by
  have c43125 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43126 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43127 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_14
  simp only [← c43125, ← c43126, ← c43127] at e_696_14
  have hr := e_696_14
  linear_combination hr

theorem publicBatchWrapper86_f13578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 63) = a (.wire 86 55) * a (.virt 17034) := by
  have c43128 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43129 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43130 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_15
  simp only [← c43128, ← c43129, ← c43130] at e_696_15
  have hr := e_696_15
  linear_combination hr

theorem publicBatchWrapper86_f13579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 67) = a (.wire 86 55) * a (.virt 17036) := by
  have c43131 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43132 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43133 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_16
  simp only [← c43131, ← c43132, ← c43133] at e_696_16
  have hr := e_696_16
  linear_combination hr

theorem publicBatchWrapper86_f13580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 71) = a (.wire 86 55) * a (.virt 17037) := by
  have c43134 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43135 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43136 := (publicBatchWrapper86_copies1348 a h).1
  have e_696_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_17
  simp only [← c43134, ← c43135, ← c43136] at e_696_17
  have hr := e_696_17
  linear_combination hr

theorem publicBatchWrapper86_f13581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 75) = a (.wire 86 55) * a (.virt 17038) := by
  have c43137 := (publicBatchWrapper86_copies1348 a h).2.1
  have c43138 := (publicBatchWrapper86_copies1348 a h).2.2.1
  have c43139 := (publicBatchWrapper86_copies1348 a h).2.2.2.1
  have e_696_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_18
  simp only [← c43137, ← c43138, ← c43139] at e_696_18
  have hr := e_696_18
  linear_combination hr

theorem publicBatchWrapper86_f13582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 79) = a (.wire 86 55) * a (.virt 17039) := by
  have c43140 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.1
  have c43141 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.1
  have c43142 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.1
  have e_696_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_19
  simp only [← c43140, ← c43141, ← c43142] at e_696_19
  have hr := e_696_19
  linear_combination hr

theorem publicBatchWrapper86_f13583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 3) = a (.wire 86 55) * a (.virt 17041) := by
  have c43143 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.1
  have c43144 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.1
  have c43145 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.1
  have e_697_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_0
  simp only [← c43143, ← c43144, ← c43145] at e_697_0
  have hr := e_697_0
  linear_combination hr

theorem publicBatchWrapper86_f13584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 7) = a (.wire 86 55) * a (.virt 17042) := by
  have c43146 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43147 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43148 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_1
  simp only [← c43146, ← c43147, ← c43148] at e_697_1
  have hr := e_697_1
  linear_combination hr

theorem publicBatchWrapper86_f13585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 11) = a (.wire 86 55) * a (.virt 17043) := by
  have c43149 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43150 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43151 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_2
  simp only [← c43149, ← c43150, ← c43151] at e_697_2
  have hr := e_697_2
  linear_combination hr

theorem publicBatchWrapper86_f13586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 15) = a (.wire 86 55) * a (.virt 17044) := by
  have c43152 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43153 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43154 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_3
  simp only [← c43152, ← c43153, ← c43154] at e_697_3
  have hr := e_697_3
  linear_combination hr

theorem publicBatchWrapper86_f13587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 19) = a (.wire 86 55) * a (.virt 17046) := by
  have c43155 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43156 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43157 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_4
  simp only [← c43155, ← c43156, ← c43157] at e_697_4
  have hr := e_697_4
  linear_combination hr

theorem publicBatchWrapper86_f13588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 23) = a (.wire 86 55) * a (.virt 17047) := by
  have c43158 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43159 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43160 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_5
  simp only [← c43158, ← c43159, ← c43160] at e_697_5
  have hr := e_697_5
  linear_combination hr

theorem publicBatchWrapper86_f13589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 27) = a (.wire 86 55) * a (.virt 17048) := by
  have c43161 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43162 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43163 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_6
  simp only [← c43161, ← c43162, ← c43163] at e_697_6
  have hr := e_697_6
  linear_combination hr

theorem publicBatchWrapper86_f13590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 31) = a (.wire 86 55) * a (.virt 17049) := by
  have c43164 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43165 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43166 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_7
  simp only [← c43164, ← c43165, ← c43166] at e_697_7
  have hr := e_697_7
  linear_combination hr

theorem publicBatchWrapper86_f13591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 35) = a (.wire 86 55) * a (.virt 17051) := by
  have c43167 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43168 := (publicBatchWrapper86_copies1349 a h).1
  have c43169 := (publicBatchWrapper86_copies1349 a h).2.1
  have e_697_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_8
  simp only [← c43167, ← c43168, ← c43169] at e_697_8
  have hr := e_697_8
  linear_combination hr

theorem publicBatchWrapper86_f13592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 39) = a (.wire 86 55) * a (.virt 17052) := by
  have c43170 := (publicBatchWrapper86_copies1349 a h).2.2.1
  have c43171 := (publicBatchWrapper86_copies1349 a h).2.2.2.1
  have c43172 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.1
  have e_697_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_9
  simp only [← c43170, ← c43171, ← c43172] at e_697_9
  have hr := e_697_9
  linear_combination hr

theorem publicBatchWrapper86_f13593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 43) = a (.wire 86 55) * a (.virt 17053) := by
  have c43173 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.1
  have c43174 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.1
  have c43175 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.1
  have e_697_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_10
  simp only [← c43173, ← c43174, ← c43175] at e_697_10
  have hr := e_697_10
  linear_combination hr

theorem publicBatchWrapper86_f13594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 47) = a (.wire 86 55) * a (.virt 17054) := by
  have c43176 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.1
  have c43177 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.1
  have c43178 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_697_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_11
  simp only [← c43176, ← c43177, ← c43178] at e_697_11
  have hr := e_697_11
  linear_combination hr

theorem publicBatchWrapper86_f13595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 51) = a (.wire 86 55) * a (.virt 17056) := by
  have c43179 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43180 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43181 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_12
  simp only [← c43179, ← c43180, ← c43181] at e_697_12
  have hr := e_697_12
  linear_combination hr

theorem publicBatchWrapper86_f13596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 55) = a (.wire 86 55) * a (.virt 17057) := by
  have c43182 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43183 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43184 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_13
  simp only [← c43182, ← c43183, ← c43184] at e_697_13
  have hr := e_697_13
  linear_combination hr

theorem publicBatchWrapper86_f13597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 59) = a (.wire 86 55) * a (.virt 17058) := by
  have c43185 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43186 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43187 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_14
  simp only [← c43185, ← c43186, ← c43187] at e_697_14
  have hr := e_697_14
  linear_combination hr

theorem publicBatchWrapper86_f13598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 63) = a (.wire 86 55) * a (.virt 17059) := by
  have c43188 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43189 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43190 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_15
  simp only [← c43188, ← c43189, ← c43190] at e_697_15
  have hr := e_697_15
  linear_combination hr

theorem publicBatchWrapper86_f13599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 67) = a (.wire 86 55) * a (.virt 17061) := by
  have c43191 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43192 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43193 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_16
  simp only [← c43191, ← c43192, ← c43193] at e_697_16
  have hr := e_697_16
  linear_combination hr

theorem publicBatchWrapper86_f13600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 71) = a (.wire 86 55) * a (.virt 17062) := by
  have c43194 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43195 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43196 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_17
  simp only [← c43194, ← c43195, ← c43196] at e_697_17
  have hr := e_697_17
  linear_combination hr

theorem publicBatchWrapper86_f13601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 75) = a (.wire 86 55) * a (.virt 17063) := by
  have c43197 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43198 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43199 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_697_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_18
  simp only [← c43197, ← c43198, ← c43199] at e_697_18
  have hr := e_697_18
  linear_combination hr

theorem publicBatchWrapper86_f13602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 79) = a (.wire 86 55) * a (.virt 17064) := by
  have c43200 := (publicBatchWrapper86_copies1350 a h).1
  have c43201 := (publicBatchWrapper86_copies1350 a h).2.1
  have c43202 := (publicBatchWrapper86_copies1350 a h).2.2.1
  have e_697_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_19
  simp only [← c43200, ← c43201, ← c43202] at e_697_19
  have hr := e_697_19
  linear_combination hr

theorem publicBatchWrapper86_f13603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 3) = a (.wire 86 55) * a (.virt 17066) := by
  have c43203 := (publicBatchWrapper86_copies1350 a h).2.2.2.1
  have c43204 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.1
  have c43205 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.1
  have e_698_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_0
  simp only [← c43203, ← c43204, ← c43205] at e_698_0
  have hr := e_698_0
  linear_combination hr

theorem publicBatchWrapper86_f13604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 7) = a (.wire 86 55) * a (.virt 17067) := by
  have c43206 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.1
  have c43207 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.1
  have c43208 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.1
  have e_698_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_1
  simp only [← c43206, ← c43207, ← c43208] at e_698_1
  have hr := e_698_1
  linear_combination hr

theorem publicBatchWrapper86_f13605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 11) = a (.wire 86 55) * a (.virt 17068) := by
  have c43209 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.1
  have c43210 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43211 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_2
  simp only [← c43209, ← c43210, ← c43211] at e_698_2
  have hr := e_698_2
  linear_combination hr

theorem publicBatchWrapper86_f13606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 15) = a (.wire 86 55) * a (.virt 17069) := by
  have c43212 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43213 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43214 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_3
  simp only [← c43212, ← c43213, ← c43214] at e_698_3
  have hr := e_698_3
  linear_combination hr

theorem publicBatchWrapper86_f13607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 19) = a (.wire 86 55) * a (.virt 17071) := by
  have c43215 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43216 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43217 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_4
  simp only [← c43215, ← c43216, ← c43217] at e_698_4
  have hr := e_698_4
  linear_combination hr

theorem publicBatchWrapper86_f13608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 23) = a (.wire 86 55) * a (.virt 17072) := by
  have c43218 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43219 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43220 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_5
  simp only [← c43218, ← c43219, ← c43220] at e_698_5
  have hr := e_698_5
  linear_combination hr

theorem publicBatchWrapper86_f13609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 27) = a (.wire 86 55) * a (.virt 17073) := by
  have c43221 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43222 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43223 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_6
  simp only [← c43221, ← c43222, ← c43223] at e_698_6
  have hr := e_698_6
  linear_combination hr

theorem publicBatchWrapper86_f13610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 31) = a (.wire 86 55) * a (.virt 17074) := by
  have c43224 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43225 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43226 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_7
  simp only [← c43224, ← c43225, ← c43226] at e_698_7
  have hr := e_698_7
  linear_combination hr

theorem publicBatchWrapper86_f13611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 35) = a (.wire 86 55) * a (.virt 17076) := by
  have c43227 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43228 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43229 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_8
  simp only [← c43227, ← c43228, ← c43229] at e_698_8
  have hr := e_698_8
  linear_combination hr

theorem publicBatchWrapper86_f13612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 39) = a (.wire 86 55) * a (.virt 17077) := by
  have c43230 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43231 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43232 := (publicBatchWrapper86_copies1351 a h).1
  have e_698_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_9
  simp only [← c43230, ← c43231, ← c43232] at e_698_9
  have hr := e_698_9
  linear_combination hr

theorem publicBatchWrapper86_f13613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 43) = a (.wire 86 55) * a (.virt 17078) := by
  have c43233 := (publicBatchWrapper86_copies1351 a h).2.1
  have c43234 := (publicBatchWrapper86_copies1351 a h).2.2.1
  have c43235 := (publicBatchWrapper86_copies1351 a h).2.2.2.1
  have e_698_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_10
  simp only [← c43233, ← c43234, ← c43235] at e_698_10
  have hr := e_698_10
  linear_combination hr

theorem publicBatchWrapper86_f13614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 47) = a (.wire 86 55) * a (.virt 17079) := by
  have c43236 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.1
  have c43237 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.1
  have c43238 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.1
  have e_698_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_11
  simp only [← c43236, ← c43237, ← c43238] at e_698_11
  have hr := e_698_11
  linear_combination hr

theorem publicBatchWrapper86_f13615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 51) = a (.wire 86 55) * a (.virt 17081) := by
  have c43239 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.1
  have c43240 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.1
  have c43241 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.1
  have e_698_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_12
  simp only [← c43239, ← c43240, ← c43241] at e_698_12
  have hr := e_698_12
  linear_combination hr

theorem publicBatchWrapper86_f13616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 55) = a (.wire 86 55) * a (.virt 17082) := by
  have c43242 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43243 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43244 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_13
  simp only [← c43242, ← c43243, ← c43244] at e_698_13
  have hr := e_698_13
  linear_combination hr

theorem publicBatchWrapper86_f13617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 59) = a (.wire 86 55) * a (.virt 17083) := by
  have c43245 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43246 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43247 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_14
  simp only [← c43245, ← c43246, ← c43247] at e_698_14
  have hr := e_698_14
  linear_combination hr

theorem publicBatchWrapper86_f13618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 63) = a (.wire 86 55) * a (.virt 17084) := by
  have c43248 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43249 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43250 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_15
  simp only [← c43248, ← c43249, ← c43250] at e_698_15
  have hr := e_698_15
  linear_combination hr

theorem publicBatchWrapper86_f13619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 67) = a (.wire 86 55) * a (.virt 17086) := by
  have c43251 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43252 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43253 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_16
  simp only [← c43251, ← c43252, ← c43253] at e_698_16
  have hr := e_698_16
  linear_combination hr

theorem publicBatchWrapper86_f13620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 71) = a (.wire 86 55) * a (.virt 17087) := by
  have c43254 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43255 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43256 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_17
  simp only [← c43254, ← c43255, ← c43256] at e_698_17
  have hr := e_698_17
  linear_combination hr

theorem publicBatchWrapper86_f13621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 75) = a (.wire 86 55) * a (.virt 17088) := by
  have c43257 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43258 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43259 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_18
  simp only [← c43257, ← c43258, ← c43259] at e_698_18
  have hr := e_698_18
  linear_combination hr

theorem publicBatchWrapper86_f13622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 79) = a (.wire 86 55) * a (.virt 17089) := by
  have c43260 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43261 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43262 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_19
  simp only [← c43260, ← c43261, ← c43262] at e_698_19
  have hr := e_698_19
  linear_combination hr

theorem publicBatchWrapper86_f13623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 3) = a (.wire 86 55) * a (.virt 17091) := by
  have c43263 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43264 := (publicBatchWrapper86_copies1352 a h).1
  have c43265 := (publicBatchWrapper86_copies1352 a h).2.1
  have e_699_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_0
  simp only [← c43263, ← c43264, ← c43265] at e_699_0
  have hr := e_699_0
  linear_combination hr

theorem publicBatchWrapper86_f13624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 7) = a (.wire 86 55) * a (.virt 17092) := by
  have c43266 := (publicBatchWrapper86_copies1352 a h).2.2.1
  have c43267 := (publicBatchWrapper86_copies1352 a h).2.2.2.1
  have c43268 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.1
  have e_699_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_1
  simp only [← c43266, ← c43267, ← c43268] at e_699_1
  have hr := e_699_1
  linear_combination hr

theorem publicBatchWrapper86_f13625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 11) = a (.wire 86 55) * a (.virt 17093) := by
  have c43269 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.1
  have c43270 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.1
  have c43271 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.1
  have e_699_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_2
  simp only [← c43269, ← c43270, ← c43271] at e_699_2
  have hr := e_699_2
  linear_combination hr

theorem publicBatchWrapper86_f13626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 15) = a (.wire 86 55) * a (.virt 17094) := by
  have c43272 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.1
  have c43273 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.1
  have c43274 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_699_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_3
  simp only [← c43272, ← c43273, ← c43274] at e_699_3
  have hr := e_699_3
  linear_combination hr

theorem publicBatchWrapper86_f13627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 19) = a (.wire 86 55) * a (.virt 17096) := by
  have c43275 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43276 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43277 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_4
  simp only [← c43275, ← c43276, ← c43277] at e_699_4
  have hr := e_699_4
  linear_combination hr

theorem publicBatchWrapper86_f13628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 23) = a (.wire 86 55) * a (.virt 17097) := by
  have c43278 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43279 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43280 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_5
  simp only [← c43278, ← c43279, ← c43280] at e_699_5
  have hr := e_699_5
  linear_combination hr

theorem publicBatchWrapper86_f13629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 27) = a (.wire 86 55) * a (.virt 17098) := by
  have c43281 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43282 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43283 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_6
  simp only [← c43281, ← c43282, ← c43283] at e_699_6
  have hr := e_699_6
  linear_combination hr

theorem publicBatchWrapper86_f13630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 31) = a (.wire 86 55) * a (.virt 17099) := by
  have c43284 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43285 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43286 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_7
  simp only [← c43284, ← c43285, ← c43286] at e_699_7
  have hr := e_699_7
  linear_combination hr

theorem publicBatchWrapper86_f13631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 35) = a (.wire 86 55) * a (.virt 17101) := by
  have c43287 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43288 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43289 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_8
  simp only [← c43287, ← c43288, ← c43289] at e_699_8
  have hr := e_699_8
  linear_combination hr

theorem publicBatchWrapper86_f13632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 39) = a (.wire 86 55) * a (.virt 17102) := by
  have c43290 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43291 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43292 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_9
  simp only [← c43290, ← c43291, ← c43292] at e_699_9
  have hr := e_699_9
  linear_combination hr

theorem publicBatchWrapper86_f13633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 43) = a (.wire 86 55) * a (.virt 17103) := by
  have c43293 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43294 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43295 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_699_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_10
  simp only [← c43293, ← c43294, ← c43295] at e_699_10
  have hr := e_699_10
  linear_combination hr

theorem publicBatchWrapper86_f13634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 47) = a (.wire 86 55) * a (.virt 17104) := by
  have c43296 := (publicBatchWrapper86_copies1353 a h).1
  have c43297 := (publicBatchWrapper86_copies1353 a h).2.1
  have c43298 := (publicBatchWrapper86_copies1353 a h).2.2.1
  have e_699_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_11
  simp only [← c43296, ← c43297, ← c43298] at e_699_11
  have hr := e_699_11
  linear_combination hr

theorem publicBatchWrapper86_f13635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 51) = a (.wire 86 55) * a (.virt 17106) := by
  have c43299 := (publicBatchWrapper86_copies1353 a h).2.2.2.1
  have c43300 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.1
  have c43301 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.1
  have e_699_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_12
  simp only [← c43299, ← c43300, ← c43301] at e_699_12
  have hr := e_699_12
  linear_combination hr

theorem publicBatchWrapper86_f13636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 55) = a (.wire 86 55) * a (.virt 17107) := by
  have c43302 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.1
  have c43303 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.1
  have c43304 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.1
  have e_699_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_13
  simp only [← c43302, ← c43303, ← c43304] at e_699_13
  have hr := e_699_13
  linear_combination hr

theorem publicBatchWrapper86_f13637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 59) = a (.wire 86 55) * a (.virt 17108) := by
  have c43305 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.1
  have c43306 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43307 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_14
  simp only [← c43305, ← c43306, ← c43307] at e_699_14
  have hr := e_699_14
  linear_combination hr

theorem publicBatchWrapper86_f13638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 63) = a (.wire 86 55) * a (.virt 17109) := by
  have c43308 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43309 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43310 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_15
  simp only [← c43308, ← c43309, ← c43310] at e_699_15
  have hr := e_699_15
  linear_combination hr

theorem publicBatchWrapper86_f13639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 67) = a (.wire 86 55) * a (.virt 17111) := by
  have c43311 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43312 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43313 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_16
  simp only [← c43311, ← c43312, ← c43313] at e_699_16
  have hr := e_699_16
  linear_combination hr

theorem publicBatchWrapper86_f13640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 71) = a (.wire 86 55) * a (.virt 17112) := by
  have c43314 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43315 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43316 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_17
  simp only [← c43314, ← c43315, ← c43316] at e_699_17
  have hr := e_699_17
  linear_combination hr

theorem publicBatchWrapper86_f13641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 75) = a (.wire 86 55) * a (.virt 17113) := by
  have c43317 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43318 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43319 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_18
  simp only [← c43317, ← c43318, ← c43319] at e_699_18
  have hr := e_699_18
  linear_combination hr

theorem publicBatchWrapper86_f13642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 79) = a (.wire 86 55) * a (.virt 17114) := by
  have c43320 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43321 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43322 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_19
  simp only [← c43320, ← c43321, ← c43322] at e_699_19
  have hr := e_699_19
  linear_combination hr

theorem publicBatchWrapper86_f13643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 3) = a (.wire 86 55) * a (.virt 17116) := by
  have c43323 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43324 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43325 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_0
  simp only [← c43323, ← c43324, ← c43325] at e_700_0
  have hr := e_700_0
  linear_combination hr

theorem publicBatchWrapper86_f13644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 7) = a (.wire 86 55) * a (.virt 17117) := by
  have c43326 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43327 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43328 := (publicBatchWrapper86_copies1354 a h).1
  have e_700_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_1
  simp only [← c43326, ← c43327, ← c43328] at e_700_1
  have hr := e_700_1
  linear_combination hr

theorem publicBatchWrapper86_f13645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 11) = a (.wire 86 55) * a (.virt 17118) := by
  have c43329 := (publicBatchWrapper86_copies1354 a h).2.1
  have c43330 := (publicBatchWrapper86_copies1354 a h).2.2.1
  have c43331 := (publicBatchWrapper86_copies1354 a h).2.2.2.1
  have e_700_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_2
  simp only [← c43329, ← c43330, ← c43331] at e_700_2
  have hr := e_700_2
  linear_combination hr

theorem publicBatchWrapper86_f13646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 15) = a (.wire 86 55) * a (.virt 17119) := by
  have c43332 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.1
  have c43333 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.1
  have c43334 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.1
  have e_700_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_3
  simp only [← c43332, ← c43333, ← c43334] at e_700_3
  have hr := e_700_3
  linear_combination hr

theorem publicBatchWrapper86_f13647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 19) = a (.wire 86 55) * a (.virt 17121) := by
  have c43335 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.1
  have c43336 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.1
  have c43337 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.1
  have e_700_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_4
  simp only [← c43335, ← c43336, ← c43337] at e_700_4
  have hr := e_700_4
  linear_combination hr

theorem publicBatchWrapper86_f13648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 23) = a (.wire 86 55) * a (.virt 17122) := by
  have c43338 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43339 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43340 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_5
  simp only [← c43338, ← c43339, ← c43340] at e_700_5
  have hr := e_700_5
  linear_combination hr

theorem publicBatchWrapper86_f13649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 27) = a (.wire 86 55) * a (.virt 17123) := by
  have c43341 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43342 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43343 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_6
  simp only [← c43341, ← c43342, ← c43343] at e_700_6
  have hr := e_700_6
  linear_combination hr

theorem publicBatchWrapper86_f13650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 31) = a (.wire 86 55) * a (.virt 17124) := by
  have c43344 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43345 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43346 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_7
  simp only [← c43344, ← c43345, ← c43346] at e_700_7
  have hr := e_700_7
  linear_combination hr

theorem publicBatchWrapper86_f13651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 35) = a (.wire 86 55) * a (.virt 17126) := by
  have c43347 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43348 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43349 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_8
  simp only [← c43347, ← c43348, ← c43349] at e_700_8
  have hr := e_700_8
  linear_combination hr

theorem publicBatchWrapper86_f13652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 39) = a (.wire 86 55) * a (.virt 17127) := by
  have c43350 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43351 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43352 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_9
  simp only [← c43350, ← c43351, ← c43352] at e_700_9
  have hr := e_700_9
  linear_combination hr

theorem publicBatchWrapper86_f13653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 43) = a (.wire 86 55) * a (.virt 17128) := by
  have c43353 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43354 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43355 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_10
  simp only [← c43353, ← c43354, ← c43355] at e_700_10
  have hr := e_700_10
  linear_combination hr

theorem publicBatchWrapper86_f13654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 47) = a (.wire 86 55) * a (.virt 17129) := by
  have c43356 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43357 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43358 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_11
  simp only [← c43356, ← c43357, ← c43358] at e_700_11
  have hr := e_700_11
  linear_combination hr

theorem publicBatchWrapper86_f13655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 51) = a (.wire 86 55) * a (.virt 17131) := by
  have c43359 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43360 := (publicBatchWrapper86_copies1355 a h).1
  have c43361 := (publicBatchWrapper86_copies1355 a h).2.1
  have e_700_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_12
  simp only [← c43359, ← c43360, ← c43361] at e_700_12
  have hr := e_700_12
  linear_combination hr

theorem publicBatchWrapper86_f13656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 55) = a (.wire 86 55) * a (.virt 17132) := by
  have c43362 := (publicBatchWrapper86_copies1355 a h).2.2.1
  have c43363 := (publicBatchWrapper86_copies1355 a h).2.2.2.1
  have c43364 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.1
  have e_700_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_13
  simp only [← c43362, ← c43363, ← c43364] at e_700_13
  have hr := e_700_13
  linear_combination hr

theorem publicBatchWrapper86_f13657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 59) = a (.wire 86 55) * a (.virt 17133) := by
  have c43365 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.1
  have c43366 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.1
  have c43367 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.1
  have e_700_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_14
  simp only [← c43365, ← c43366, ← c43367] at e_700_14
  have hr := e_700_14
  linear_combination hr

theorem publicBatchWrapper86_f13658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 63) = a (.wire 86 55) * a (.virt 17134) := by
  have c43368 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.1
  have c43369 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.1
  have c43370 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_700_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_15
  simp only [← c43368, ← c43369, ← c43370] at e_700_15
  have hr := e_700_15
  linear_combination hr

theorem publicBatchWrapper86_f13659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 67) = a (.wire 86 55) * a (.virt 17136) := by
  have c43371 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43372 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43373 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_16
  simp only [← c43371, ← c43372, ← c43373] at e_700_16
  have hr := e_700_16
  linear_combination hr

theorem publicBatchWrapper86_f13660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 71) = a (.wire 86 55) * a (.virt 17137) := by
  have c43374 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43375 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43376 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_17
  simp only [← c43374, ← c43375, ← c43376] at e_700_17
  have hr := e_700_17
  linear_combination hr

theorem publicBatchWrapper86_f13661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 75) = a (.wire 86 55) * a (.virt 17138) := by
  have c43377 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43378 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43379 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_18
  simp only [← c43377, ← c43378, ← c43379] at e_700_18
  have hr := e_700_18
  linear_combination hr

theorem publicBatchWrapper86_f13662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 79) = a (.wire 86 55) * a (.virt 17139) := by
  have c43380 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43381 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43382 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_19
  simp only [← c43380, ← c43381, ← c43382] at e_700_19
  have hr := e_700_19
  linear_combination hr

theorem publicBatchWrapper86_f13663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 3) = a (.wire 86 55) * a (.virt 17141) := by
  have c43383 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43384 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43385 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_0
  simp only [← c43383, ← c43384, ← c43385] at e_701_0
  have hr := e_701_0
  linear_combination hr

theorem publicBatchWrapper86_f13664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 7) = a (.wire 86 55) * a (.virt 17142) := by
  have c43386 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43387 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43388 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_1
  simp only [← c43386, ← c43387, ← c43388] at e_701_1
  have hr := e_701_1
  linear_combination hr

theorem publicBatchWrapper86_f13665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 11) = a (.wire 86 55) * a (.virt 17143) := by
  have c43389 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43390 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43391 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_701_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_2
  simp only [← c43389, ← c43390, ← c43391] at e_701_2
  have hr := e_701_2
  linear_combination hr

theorem publicBatchWrapper86_f13666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 15) = a (.wire 86 55) * a (.virt 17144) := by
  have c43392 := (publicBatchWrapper86_copies1356 a h).1
  have c43393 := (publicBatchWrapper86_copies1356 a h).2.1
  have c43394 := (publicBatchWrapper86_copies1356 a h).2.2.1
  have e_701_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_3
  simp only [← c43392, ← c43393, ← c43394] at e_701_3
  have hr := e_701_3
  linear_combination hr

theorem publicBatchWrapper86_f13667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 19) = a (.wire 86 55) * a (.virt 17146) := by
  have c43395 := (publicBatchWrapper86_copies1356 a h).2.2.2.1
  have c43396 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.1
  have c43397 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.1
  have e_701_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_4
  simp only [← c43395, ← c43396, ← c43397] at e_701_4
  have hr := e_701_4
  linear_combination hr

theorem publicBatchWrapper86_f13668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 23) = a (.wire 86 55) * a (.virt 17147) := by
  have c43398 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.1
  have c43399 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.1
  have c43400 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.1
  have e_701_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_5
  simp only [← c43398, ← c43399, ← c43400] at e_701_5
  have hr := e_701_5
  linear_combination hr

theorem publicBatchWrapper86_f13669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 27) = a (.wire 86 55) * a (.virt 17148) := by
  have c43401 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.1
  have c43402 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43403 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_6
  simp only [← c43401, ← c43402, ← c43403] at e_701_6
  have hr := e_701_6
  linear_combination hr

theorem publicBatchWrapper86_f13670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 31) = a (.wire 86 55) * a (.virt 17149) := by
  have c43404 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43405 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43406 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_7
  simp only [← c43404, ← c43405, ← c43406] at e_701_7
  have hr := e_701_7
  linear_combination hr

theorem publicBatchWrapper86_f13671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 35) = a (.wire 86 55) * a (.virt 17151) := by
  have c43407 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43408 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43409 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_8
  simp only [← c43407, ← c43408, ← c43409] at e_701_8
  have hr := e_701_8
  linear_combination hr

theorem publicBatchWrapper86_f13672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 39) = a (.wire 86 55) * a (.virt 17152) := by
  have c43410 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43411 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43412 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_9
  simp only [← c43410, ← c43411, ← c43412] at e_701_9
  have hr := e_701_9
  linear_combination hr

theorem publicBatchWrapper86_f13673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 43) = a (.wire 86 55) * a (.virt 17153) := by
  have c43413 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43414 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43415 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_10
  simp only [← c43413, ← c43414, ← c43415] at e_701_10
  have hr := e_701_10
  linear_combination hr

theorem publicBatchWrapper86_f13674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 47) = a (.wire 86 55) * a (.virt 17154) := by
  have c43416 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43417 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43418 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_11
  simp only [← c43416, ← c43417, ← c43418] at e_701_11
  have hr := e_701_11
  linear_combination hr

theorem publicBatchWrapper86_f13675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 51) = a (.wire 86 55) * a (.virt 17156) := by
  have c43419 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43420 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43421 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_12
  simp only [← c43419, ← c43420, ← c43421] at e_701_12
  have hr := e_701_12
  linear_combination hr

theorem publicBatchWrapper86_f13676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 55) = a (.wire 86 55) * a (.virt 17157) := by
  have c43422 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43423 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43424 := (publicBatchWrapper86_copies1357 a h).1
  have e_701_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_13
  simp only [← c43422, ← c43423, ← c43424] at e_701_13
  have hr := e_701_13
  linear_combination hr

theorem publicBatchWrapper86_f13677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 59) = a (.wire 86 55) * a (.virt 17158) := by
  have c43425 := (publicBatchWrapper86_copies1357 a h).2.1
  have c43426 := (publicBatchWrapper86_copies1357 a h).2.2.1
  have c43427 := (publicBatchWrapper86_copies1357 a h).2.2.2.1
  have e_701_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_14
  simp only [← c43425, ← c43426, ← c43427] at e_701_14
  have hr := e_701_14
  linear_combination hr

theorem publicBatchWrapper86_f13678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 63) = a (.wire 86 55) * a (.virt 17159) := by
  have c43428 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.1
  have c43429 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.1
  have c43430 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.1
  have e_701_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_15
  simp only [← c43428, ← c43429, ← c43430] at e_701_15
  have hr := e_701_15
  linear_combination hr

theorem publicBatchWrapper86_f13679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 67) = a (.wire 86 55) * a (.virt 17161) := by
  have c43431 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.1
  have c43432 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.1
  have c43433 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.1
  have e_701_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_16
  simp only [← c43431, ← c43432, ← c43433] at e_701_16
  have hr := e_701_16
  linear_combination hr

theorem publicBatchWrapper86_f13680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 71) = a (.wire 86 55) * a (.virt 17162) := by
  have c43434 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43435 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43436 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_17
  simp only [← c43434, ← c43435, ← c43436] at e_701_17
  have hr := e_701_17
  linear_combination hr

theorem publicBatchWrapper86_f13681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 75) = a (.wire 86 55) * a (.virt 17163) := by
  have c43437 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43438 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43439 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_18
  simp only [← c43437, ← c43438, ← c43439] at e_701_18
  have hr := e_701_18
  linear_combination hr

theorem publicBatchWrapper86_f13682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 79) = a (.wire 86 55) * a (.virt 17164) := by
  have c43440 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43441 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43442 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_19
  simp only [← c43440, ← c43441, ← c43442] at e_701_19
  have hr := e_701_19
  linear_combination hr

theorem publicBatchWrapper86_f13683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 3) = a (.wire 86 55) * a (.virt 17166) := by
  have c43443 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43444 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43445 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_0
  simp only [← c43443, ← c43444, ← c43445] at e_702_0
  have hr := e_702_0
  linear_combination hr

theorem publicBatchWrapper86_f13684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 7) = a (.wire 86 55) * a (.virt 17167) := by
  have c43446 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43447 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43448 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_1
  simp only [← c43446, ← c43447, ← c43448] at e_702_1
  have hr := e_702_1
  linear_combination hr

theorem publicBatchWrapper86_f13685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 11) = a (.wire 86 55) * a (.virt 17168) := by
  have c43449 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43450 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43451 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_2
  simp only [← c43449, ← c43450, ← c43451] at e_702_2
  have hr := e_702_2
  linear_combination hr

theorem publicBatchWrapper86_f13686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 15) = a (.wire 86 55) * a (.virt 17169) := by
  have c43452 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43453 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43454 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_3
  simp only [← c43452, ← c43453, ← c43454] at e_702_3
  have hr := e_702_3
  linear_combination hr

theorem publicBatchWrapper86_f13687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 19) = a (.wire 1 35) * a (.virt 168) := by
  have c43455 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43456 := (publicBatchWrapper86_copies1358 a h).1
  have c43457 := (publicBatchWrapper86_copies1358 a h).2.1
  have e_702_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_4
  simp only [← c43455, ← c43456, ← c43457] at e_702_4
  have hr := e_702_4
  linear_combination hr

theorem publicBatchWrapper86_f13688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 23) = a (.wire 1 35) * a (.virt 169) := by
  have c43458 := (publicBatchWrapper86_copies1358 a h).2.2.1
  have c43459 := (publicBatchWrapper86_copies1358 a h).2.2.2.1
  have c43460 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.1
  have e_702_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_5
  simp only [← c43458, ← c43459, ← c43460] at e_702_5
  have hr := e_702_5
  linear_combination hr

theorem publicBatchWrapper86_f13689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 27) = a (.wire 1 35) * a (.virt 170) := by
  have c43461 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.1
  have c43462 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.1
  have c43463 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.1
  have e_702_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_6
  simp only [← c43461, ← c43462, ← c43463] at e_702_6
  have hr := e_702_6
  linear_combination hr

theorem publicBatchWrapper86_f13690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 31) = a (.wire 1 35) * a (.virt 171) := by
  have c43464 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.1
  have c43465 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.1
  have c43466 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_702_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_7
  simp only [← c43464, ← c43465, ← c43466] at e_702_7
  have hr := e_702_7
  linear_combination hr

theorem publicBatchWrapper86_f13691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 35) = a (.wire 1 35) * a (.virt 172) := by
  have c43467 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43468 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43469 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_8
  simp only [← c43467, ← c43468, ← c43469] at e_702_8
  have hr := e_702_8
  linear_combination hr

theorem publicBatchWrapper86_f13692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 39) = a (.wire 1 35) * a (.virt 173) := by
  have c43470 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43471 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43472 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_9
  simp only [← c43470, ← c43471, ← c43472] at e_702_9
  have hr := e_702_9
  linear_combination hr

theorem publicBatchWrapper86_f13693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 43) = a (.wire 1 35) * a (.virt 174) := by
  have c43473 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43474 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43475 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_10
  simp only [← c43473, ← c43474, ← c43475] at e_702_10
  have hr := e_702_10
  linear_combination hr

theorem publicBatchWrapper86_f13694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 47) = a (.wire 1 35) * a (.virt 175) := by
  have c43476 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43477 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43478 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_11
  simp only [← c43476, ← c43477, ← c43478] at e_702_11
  have hr := e_702_11
  linear_combination hr

theorem publicBatchWrapper86_f13695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 51) = a (.wire 1 35) * a (.virt 176) := by
  have c43479 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43480 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43481 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_12
  simp only [← c43479, ← c43480, ← c43481] at e_702_12
  have hr := e_702_12
  linear_combination hr

theorem publicBatchWrapper86_f13696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 55) = a (.wire 1 35) * a (.virt 177) := by
  have c43482 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43483 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43484 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_13
  simp only [← c43482, ← c43483, ← c43484] at e_702_13
  have hr := e_702_13
  linear_combination hr

theorem publicBatchWrapper86_f13697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 59) = a (.wire 1 35) * a (.virt 178) := by
  have c43485 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43486 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43487 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_702_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_14
  simp only [← c43485, ← c43486, ← c43487] at e_702_14
  have hr := e_702_14
  linear_combination hr

theorem publicBatchWrapper86_f13698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 63) = a (.wire 1 35) * a (.virt 179) := by
  have c43488 := (publicBatchWrapper86_copies1359 a h).1
  have c43489 := (publicBatchWrapper86_copies1359 a h).2.1
  have c43490 := (publicBatchWrapper86_copies1359 a h).2.2.1
  have e_702_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_15
  simp only [← c43488, ← c43489, ← c43490] at e_702_15
  have hr := e_702_15
  linear_combination hr

theorem publicBatchWrapper86_f13699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 67) = a (.wire 1 35) * a (.virt 180) := by
  have c43491 := (publicBatchWrapper86_copies1359 a h).2.2.2.1
  have c43492 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.1
  have c43493 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.1
  have e_702_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_16
  simp only [← c43491, ← c43492, ← c43493] at e_702_16
  have hr := e_702_16
  linear_combination hr

theorem publicBatchWrapper86_f13700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 71) = a (.wire 1 35) * a (.virt 181) := by
  have c43494 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.1
  have c43495 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.1
  have c43496 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.1
  have e_702_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_17
  simp only [← c43494, ← c43495, ← c43496] at e_702_17
  have hr := e_702_17
  linear_combination hr

theorem publicBatchWrapper86_f13701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 75) = a (.wire 1 35) * a (.virt 182) := by
  have c43497 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.1
  have c43498 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43499 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_18
  simp only [← c43497, ← c43498, ← c43499] at e_702_18
  have hr := e_702_18
  linear_combination hr

theorem publicBatchWrapper86_f13702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 79) = a (.wire 1 35) * a (.virt 183) := by
  have c43500 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43501 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43502 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_19
  simp only [← c43500, ← c43501, ← c43502] at e_702_19
  have hr := e_702_19
  linear_combination hr

theorem publicBatchWrapper86_f13703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 3) = a (.wire 1 35) * a (.virt 184) := by
  have c43503 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43504 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43505 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_0
  simp only [← c43503, ← c43504, ← c43505] at e_703_0
  have hr := e_703_0
  linear_combination hr

theorem publicBatchWrapper86_f13704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 7) = a (.wire 1 35) * a (.virt 185) := by
  have c43506 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43507 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43508 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_1
  simp only [← c43506, ← c43507, ← c43508] at e_703_1
  have hr := e_703_1
  linear_combination hr

theorem publicBatchWrapper86_f13705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 11) = a (.wire 1 35) * a (.virt 186) := by
  have c43509 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43510 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43511 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_2
  simp only [← c43509, ← c43510, ← c43511] at e_703_2
  have hr := e_703_2
  linear_combination hr

theorem publicBatchWrapper86_f13706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 15) = a (.wire 1 35) * a (.virt 187) := by
  have c43512 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43513 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43514 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_3
  simp only [← c43512, ← c43513, ← c43514] at e_703_3
  have hr := e_703_3
  linear_combination hr

theorem publicBatchWrapper86_f13707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 19) = a (.wire 1 35) * a (.virt 188) := by
  have c43515 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43516 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43517 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_4
  simp only [← c43515, ← c43516, ← c43517] at e_703_4
  have hr := e_703_4
  linear_combination hr

theorem publicBatchWrapper86_f13708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 23) = a (.wire 1 35) * a (.virt 189) := by
  have c43518 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43519 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43520 := (publicBatchWrapper86_copies1360 a h).1
  have e_703_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_5
  simp only [← c43518, ← c43519, ← c43520] at e_703_5
  have hr := e_703_5
  linear_combination hr

theorem publicBatchWrapper86_f13709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 27) = a (.wire 1 35) * a (.virt 190) := by
  have c43521 := (publicBatchWrapper86_copies1360 a h).2.1
  have c43522 := (publicBatchWrapper86_copies1360 a h).2.2.1
  have c43523 := (publicBatchWrapper86_copies1360 a h).2.2.2.1
  have e_703_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_6
  simp only [← c43521, ← c43522, ← c43523] at e_703_6
  have hr := e_703_6
  linear_combination hr

theorem publicBatchWrapper86_f13710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 31) = a (.wire 1 35) * a (.virt 191) := by
  have c43524 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.1
  have c43525 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.1
  have c43526 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.1
  have e_703_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_7
  simp only [← c43524, ← c43525, ← c43526] at e_703_7
  have hr := e_703_7
  linear_combination hr

end Plonky2Spec.Generated
