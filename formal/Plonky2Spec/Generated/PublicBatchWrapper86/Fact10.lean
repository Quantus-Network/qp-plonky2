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

theorem publicBatchWrapper86_f9711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 35) = a (.wire 55 59) * a (.virt 10961) := by
  have c31527 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.1
  have c31528 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.1
  have c31529 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.1
  have e_503_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_8
  simp only [← c31527, ← c31528, ← c31529] at e_503_8
  have hr := e_503_8
  linear_combination hr

theorem publicBatchWrapper86_f9712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 39) = a (.wire 55 59) * a (.virt 10962) := by
  have c31530 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31531 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31532 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_9
  simp only [← c31530, ← c31531, ← c31532] at e_503_9
  have hr := e_503_9
  linear_combination hr

theorem publicBatchWrapper86_f9713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 43) = a (.wire 55 59) * a (.virt 10963) := by
  have c31533 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31534 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31535 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_10
  simp only [← c31533, ← c31534, ← c31535] at e_503_10
  have hr := e_503_10
  linear_combination hr

theorem publicBatchWrapper86_f9714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 47) = a (.wire 55 59) * a (.virt 10964) := by
  have c31536 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31537 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31538 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_11
  simp only [← c31536, ← c31537, ← c31538] at e_503_11
  have hr := e_503_11
  linear_combination hr

theorem publicBatchWrapper86_f9715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 51) = a (.wire 55 59) * a (.virt 10966) := by
  have c31539 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31540 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31541 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_12
  simp only [← c31539, ← c31540, ← c31541] at e_503_12
  have hr := e_503_12
  linear_combination hr

theorem publicBatchWrapper86_f9716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 55) = a (.wire 55 59) * a (.virt 10967) := by
  have c31542 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31543 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31544 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_13
  simp only [← c31542, ← c31543, ← c31544] at e_503_13
  have hr := e_503_13
  linear_combination hr

theorem publicBatchWrapper86_f9717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 59) = a (.wire 55 59) * a (.virt 10968) := by
  have c31545 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31546 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31547 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_14
  simp only [← c31545, ← c31546, ← c31547] at e_503_14
  have hr := e_503_14
  linear_combination hr

theorem publicBatchWrapper86_f9718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 63) = a (.wire 55 59) * a (.virt 10969) := by
  have c31548 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31549 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31550 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_15
  simp only [← c31548, ← c31549, ← c31550] at e_503_15
  have hr := e_503_15
  linear_combination hr

theorem publicBatchWrapper86_f9719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 67) = a (.wire 57 15) * a (.virt 11011) := by
  have c31551 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31552 := (publicBatchWrapper86_copies986 a h).1
  have c31553 := (publicBatchWrapper86_copies986 a h).2.1
  have e_503_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_16
  simp only [← c31551, ← c31552, ← c31553] at e_503_16
  have hr := e_503_16
  linear_combination hr

theorem publicBatchWrapper86_f9720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 71) = a (.wire 57 15) * a (.virt 11012) := by
  have c31554 := (publicBatchWrapper86_copies986 a h).2.2.1
  have c31555 := (publicBatchWrapper86_copies986 a h).2.2.2.1
  have c31556 := (publicBatchWrapper86_copies986 a h).2.2.2.2.1
  have e_503_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_17
  simp only [← c31554, ← c31555, ← c31556] at e_503_17
  have hr := e_503_17
  linear_combination hr

theorem publicBatchWrapper86_f9721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 75) = a (.wire 57 15) * a (.virt 11013) := by
  have c31557 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.1
  have c31558 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.1
  have c31559 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.1
  have e_503_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_18
  simp only [← c31557, ← c31558, ← c31559] at e_503_18
  have hr := e_503_18
  linear_combination hr

theorem publicBatchWrapper86_f9722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 79) = a (.wire 57 15) * a (.virt 11014) := by
  have c31560 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.1
  have c31561 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.1
  have c31562 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_503_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_19
  simp only [← c31560, ← c31561, ← c31562] at e_503_19
  have hr := e_503_19
  linear_combination hr

theorem publicBatchWrapper86_f9723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 3) = a (.wire 57 15) * a (.virt 11016) := by
  have c31563 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31564 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31565 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_0
  simp only [← c31563, ← c31564, ← c31565] at e_504_0
  have hr := e_504_0
  linear_combination hr

theorem publicBatchWrapper86_f9724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 7) = a (.wire 57 15) * a (.virt 11017) := by
  have c31566 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31567 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31568 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_1
  simp only [← c31566, ← c31567, ← c31568] at e_504_1
  have hr := e_504_1
  linear_combination hr

theorem publicBatchWrapper86_f9725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 11) = a (.wire 57 15) * a (.virt 11018) := by
  have c31569 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31570 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31571 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_2
  simp only [← c31569, ← c31570, ← c31571] at e_504_2
  have hr := e_504_2
  linear_combination hr

theorem publicBatchWrapper86_f9726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 15) = a (.wire 57 15) * a (.virt 11019) := by
  have c31572 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31573 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31574 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_3
  simp only [← c31572, ← c31573, ← c31574] at e_504_3
  have hr := e_504_3
  linear_combination hr

theorem publicBatchWrapper86_f9727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 19) = a (.wire 57 15) * a (.virt 11021) := by
  have c31575 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31576 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31577 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_4
  simp only [← c31575, ← c31576, ← c31577] at e_504_4
  have hr := e_504_4
  linear_combination hr

theorem publicBatchWrapper86_f9728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 23) = a (.wire 57 15) * a (.virt 11022) := by
  have c31578 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31579 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31580 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_5
  simp only [← c31578, ← c31579, ← c31580] at e_504_5
  have hr := e_504_5
  linear_combination hr

theorem publicBatchWrapper86_f9729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 27) = a (.wire 57 15) * a (.virt 11023) := by
  have c31581 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31582 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31583 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_504_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_6
  simp only [← c31581, ← c31582, ← c31583] at e_504_6
  have hr := e_504_6
  linear_combination hr

theorem publicBatchWrapper86_f9730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 31) = a (.wire 57 15) * a (.virt 11024) := by
  have c31584 := (publicBatchWrapper86_copies987 a h).1
  have c31585 := (publicBatchWrapper86_copies987 a h).2.1
  have c31586 := (publicBatchWrapper86_copies987 a h).2.2.1
  have e_504_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_7
  simp only [← c31584, ← c31585, ← c31586] at e_504_7
  have hr := e_504_7
  linear_combination hr

theorem publicBatchWrapper86_f9731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 35) = a (.wire 57 15) * a (.virt 11026) := by
  have c31587 := (publicBatchWrapper86_copies987 a h).2.2.2.1
  have c31588 := (publicBatchWrapper86_copies987 a h).2.2.2.2.1
  have c31589 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.1
  have e_504_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_8
  simp only [← c31587, ← c31588, ← c31589] at e_504_8
  have hr := e_504_8
  linear_combination hr

theorem publicBatchWrapper86_f9732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 39) = a (.wire 57 15) * a (.virt 11027) := by
  have c31590 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.1
  have c31591 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.1
  have c31592 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.1
  have e_504_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_9
  simp only [← c31590, ← c31591, ← c31592] at e_504_9
  have hr := e_504_9
  linear_combination hr

theorem publicBatchWrapper86_f9733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 43) = a (.wire 57 15) * a (.virt 11028) := by
  have c31593 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.1
  have c31594 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31595 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_10
  simp only [← c31593, ← c31594, ← c31595] at e_504_10
  have hr := e_504_10
  linear_combination hr

theorem publicBatchWrapper86_f9734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 47) = a (.wire 57 15) * a (.virt 11029) := by
  have c31596 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31597 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31598 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_11
  simp only [← c31596, ← c31597, ← c31598] at e_504_11
  have hr := e_504_11
  linear_combination hr

theorem publicBatchWrapper86_f9735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 51) = a (.wire 57 15) * a (.virt 11031) := by
  have c31599 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31600 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31601 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_12
  simp only [← c31599, ← c31600, ← c31601] at e_504_12
  have hr := e_504_12
  linear_combination hr

theorem publicBatchWrapper86_f9736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 55) = a (.wire 57 15) * a (.virt 11032) := by
  have c31602 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31603 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31604 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_13
  simp only [← c31602, ← c31603, ← c31604] at e_504_13
  have hr := e_504_13
  linear_combination hr

theorem publicBatchWrapper86_f9737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 59) = a (.wire 57 15) * a (.virt 11033) := by
  have c31605 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31606 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31607 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_14
  simp only [← c31605, ← c31606, ← c31607] at e_504_14
  have hr := e_504_14
  linear_combination hr

theorem publicBatchWrapper86_f9738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 63) = a (.wire 57 15) * a (.virt 11034) := by
  have c31608 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31609 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31610 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_15
  simp only [← c31608, ← c31609, ← c31610] at e_504_15
  have hr := e_504_15
  linear_combination hr

theorem publicBatchWrapper86_f9739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 67) = a (.wire 57 15) * a (.virt 11036) := by
  have c31611 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31612 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31613 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_16
  simp only [← c31611, ← c31612, ← c31613] at e_504_16
  have hr := e_504_16
  linear_combination hr

theorem publicBatchWrapper86_f9740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 71) = a (.wire 57 15) * a (.virt 11037) := by
  have c31614 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31615 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31616 := (publicBatchWrapper86_copies988 a h).1
  have e_504_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_17
  simp only [← c31614, ← c31615, ← c31616] at e_504_17
  have hr := e_504_17
  linear_combination hr

theorem publicBatchWrapper86_f9741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 75) = a (.wire 57 15) * a (.virt 11038) := by
  have c31617 := (publicBatchWrapper86_copies988 a h).2.1
  have c31618 := (publicBatchWrapper86_copies988 a h).2.2.1
  have c31619 := (publicBatchWrapper86_copies988 a h).2.2.2.1
  have e_504_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_18
  simp only [← c31617, ← c31618, ← c31619] at e_504_18
  have hr := e_504_18
  linear_combination hr

theorem publicBatchWrapper86_f9742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 79) = a (.wire 57 15) * a (.virt 11039) := by
  have c31620 := (publicBatchWrapper86_copies988 a h).2.2.2.2.1
  have c31621 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.1
  have c31622 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.1
  have e_504_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_19
  simp only [← c31620, ← c31621, ← c31622] at e_504_19
  have hr := e_504_19
  linear_combination hr

theorem publicBatchWrapper86_f9743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 3) = a (.wire 57 15) * a (.virt 11041) := by
  have c31623 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.1
  have c31624 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.1
  have c31625 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.1
  have e_505_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_0
  simp only [← c31623, ← c31624, ← c31625] at e_505_0
  have hr := e_505_0
  linear_combination hr

theorem publicBatchWrapper86_f9744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 7) = a (.wire 57 15) * a (.virt 11042) := by
  have c31626 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31627 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31628 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_1
  simp only [← c31626, ← c31627, ← c31628] at e_505_1
  have hr := e_505_1
  linear_combination hr

theorem publicBatchWrapper86_f9745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 11) = a (.wire 57 15) * a (.virt 11043) := by
  have c31629 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31630 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31631 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_2
  simp only [← c31629, ← c31630, ← c31631] at e_505_2
  have hr := e_505_2
  linear_combination hr

theorem publicBatchWrapper86_f9746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 15) = a (.wire 57 15) * a (.virt 11044) := by
  have c31632 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31633 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31634 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_3
  simp only [← c31632, ← c31633, ← c31634] at e_505_3
  have hr := e_505_3
  linear_combination hr

theorem publicBatchWrapper86_f9747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 19) = a (.wire 57 15) * a (.virt 11046) := by
  have c31635 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31636 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31637 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_4
  simp only [← c31635, ← c31636, ← c31637] at e_505_4
  have hr := e_505_4
  linear_combination hr

theorem publicBatchWrapper86_f9748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 23) = a (.wire 57 15) * a (.virt 11047) := by
  have c31638 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31639 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31640 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_5
  simp only [← c31638, ← c31639, ← c31640] at e_505_5
  have hr := e_505_5
  linear_combination hr

theorem publicBatchWrapper86_f9749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 27) = a (.wire 57 15) * a (.virt 11048) := by
  have c31641 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31642 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31643 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_6
  simp only [← c31641, ← c31642, ← c31643] at e_505_6
  have hr := e_505_6
  linear_combination hr

theorem publicBatchWrapper86_f9750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 31) = a (.wire 57 15) * a (.virt 11049) := by
  have c31644 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31645 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31646 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_7
  simp only [← c31644, ← c31645, ← c31646] at e_505_7
  have hr := e_505_7
  linear_combination hr

theorem publicBatchWrapper86_f9751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 35) = a (.wire 57 15) * a (.virt 11051) := by
  have c31647 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31648 := (publicBatchWrapper86_copies989 a h).1
  have c31649 := (publicBatchWrapper86_copies989 a h).2.1
  have e_505_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_8
  simp only [← c31647, ← c31648, ← c31649] at e_505_8
  have hr := e_505_8
  linear_combination hr

theorem publicBatchWrapper86_f9752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 39) = a (.wire 57 15) * a (.virt 11052) := by
  have c31650 := (publicBatchWrapper86_copies989 a h).2.2.1
  have c31651 := (publicBatchWrapper86_copies989 a h).2.2.2.1
  have c31652 := (publicBatchWrapper86_copies989 a h).2.2.2.2.1
  have e_505_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_9
  simp only [← c31650, ← c31651, ← c31652] at e_505_9
  have hr := e_505_9
  linear_combination hr

theorem publicBatchWrapper86_f9753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 43) = a (.wire 57 15) * a (.virt 11053) := by
  have c31653 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.1
  have c31654 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.1
  have c31655 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.1
  have e_505_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_10
  simp only [← c31653, ← c31654, ← c31655] at e_505_10
  have hr := e_505_10
  linear_combination hr

theorem publicBatchWrapper86_f9754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 47) = a (.wire 57 15) * a (.virt 11054) := by
  have c31656 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.1
  have c31657 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.1
  have c31658 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_505_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_11
  simp only [← c31656, ← c31657, ← c31658] at e_505_11
  have hr := e_505_11
  linear_combination hr

theorem publicBatchWrapper86_f9755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 51) = a (.wire 57 15) * a (.virt 11056) := by
  have c31659 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31660 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31661 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_12
  simp only [← c31659, ← c31660, ← c31661] at e_505_12
  have hr := e_505_12
  linear_combination hr

theorem publicBatchWrapper86_f9756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 55) = a (.wire 57 15) * a (.virt 11057) := by
  have c31662 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31663 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31664 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_13
  simp only [← c31662, ← c31663, ← c31664] at e_505_13
  have hr := e_505_13
  linear_combination hr

theorem publicBatchWrapper86_f9757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 59) = a (.wire 57 15) * a (.virt 11058) := by
  have c31665 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31666 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31667 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_14
  simp only [← c31665, ← c31666, ← c31667] at e_505_14
  have hr := e_505_14
  linear_combination hr

theorem publicBatchWrapper86_f9758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 63) = a (.wire 57 15) * a (.virt 11059) := by
  have c31668 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31669 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31670 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_15
  simp only [← c31668, ← c31669, ← c31670] at e_505_15
  have hr := e_505_15
  linear_combination hr

theorem publicBatchWrapper86_f9759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 67) = a (.wire 57 15) * a (.virt 11061) := by
  have c31671 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31672 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31673 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_16
  simp only [← c31671, ← c31672, ← c31673] at e_505_16
  have hr := e_505_16
  linear_combination hr

theorem publicBatchWrapper86_f9760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 71) = a (.wire 57 15) * a (.virt 11062) := by
  have c31674 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31675 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31676 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_17
  simp only [← c31674, ← c31675, ← c31676] at e_505_17
  have hr := e_505_17
  linear_combination hr

theorem publicBatchWrapper86_f9761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 75) = a (.wire 57 15) * a (.virt 11063) := by
  have c31677 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31678 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31679 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_505_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_18
  simp only [← c31677, ← c31678, ← c31679] at e_505_18
  have hr := e_505_18
  linear_combination hr

theorem publicBatchWrapper86_f9762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 79) = a (.wire 57 15) * a (.virt 11064) := by
  have c31680 := (publicBatchWrapper86_copies990 a h).1
  have c31681 := (publicBatchWrapper86_copies990 a h).2.1
  have c31682 := (publicBatchWrapper86_copies990 a h).2.2.1
  have e_505_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_19
  simp only [← c31680, ← c31681, ← c31682] at e_505_19
  have hr := e_505_19
  linear_combination hr

theorem publicBatchWrapper86_f9763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 3) = a (.wire 57 15) * a (.virt 11066) := by
  have c31683 := (publicBatchWrapper86_copies990 a h).2.2.2.1
  have c31684 := (publicBatchWrapper86_copies990 a h).2.2.2.2.1
  have c31685 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.1
  have e_506_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_0
  simp only [← c31683, ← c31684, ← c31685] at e_506_0
  have hr := e_506_0
  linear_combination hr

theorem publicBatchWrapper86_f9764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 7) = a (.wire 57 15) * a (.virt 11067) := by
  have c31686 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.1
  have c31687 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.1
  have c31688 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.1
  have e_506_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_1
  simp only [← c31686, ← c31687, ← c31688] at e_506_1
  have hr := e_506_1
  linear_combination hr

theorem publicBatchWrapper86_f9765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 11) = a (.wire 57 15) * a (.virt 11068) := by
  have c31689 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.1
  have c31690 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31691 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_2
  simp only [← c31689, ← c31690, ← c31691] at e_506_2
  have hr := e_506_2
  linear_combination hr

theorem publicBatchWrapper86_f9766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 15) = a (.wire 57 15) * a (.virt 11069) := by
  have c31692 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31693 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31694 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_3
  simp only [← c31692, ← c31693, ← c31694] at e_506_3
  have hr := e_506_3
  linear_combination hr

theorem publicBatchWrapper86_f9767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 19) = a (.wire 57 15) * a (.virt 11071) := by
  have c31695 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31696 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31697 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_4
  simp only [← c31695, ← c31696, ← c31697] at e_506_4
  have hr := e_506_4
  linear_combination hr

theorem publicBatchWrapper86_f9768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 23) = a (.wire 57 15) * a (.virt 11072) := by
  have c31698 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31699 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31700 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_5
  simp only [← c31698, ← c31699, ← c31700] at e_506_5
  have hr := e_506_5
  linear_combination hr

theorem publicBatchWrapper86_f9769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 27) = a (.wire 57 15) * a (.virt 11073) := by
  have c31701 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31702 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31703 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_6
  simp only [← c31701, ← c31702, ← c31703] at e_506_6
  have hr := e_506_6
  linear_combination hr

theorem publicBatchWrapper86_f9770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 31) = a (.wire 57 15) * a (.virt 11074) := by
  have c31704 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31705 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31706 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_7
  simp only [← c31704, ← c31705, ← c31706] at e_506_7
  have hr := e_506_7
  linear_combination hr

theorem publicBatchWrapper86_f9771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 35) = a (.wire 57 15) * a (.virt 11076) := by
  have c31707 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31708 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31709 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_8
  simp only [← c31707, ← c31708, ← c31709] at e_506_8
  have hr := e_506_8
  linear_combination hr

theorem publicBatchWrapper86_f9772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 39) = a (.wire 57 15) * a (.virt 11077) := by
  have c31710 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31711 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31712 := (publicBatchWrapper86_copies991 a h).1
  have e_506_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_9
  simp only [← c31710, ← c31711, ← c31712] at e_506_9
  have hr := e_506_9
  linear_combination hr

theorem publicBatchWrapper86_f9773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 43) = a (.wire 57 15) * a (.virt 11078) := by
  have c31713 := (publicBatchWrapper86_copies991 a h).2.1
  have c31714 := (publicBatchWrapper86_copies991 a h).2.2.1
  have c31715 := (publicBatchWrapper86_copies991 a h).2.2.2.1
  have e_506_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_10
  simp only [← c31713, ← c31714, ← c31715] at e_506_10
  have hr := e_506_10
  linear_combination hr

theorem publicBatchWrapper86_f9774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 47) = a (.wire 57 15) * a (.virt 11079) := by
  have c31716 := (publicBatchWrapper86_copies991 a h).2.2.2.2.1
  have c31717 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.1
  have c31718 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.1
  have e_506_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_11
  simp only [← c31716, ← c31717, ← c31718] at e_506_11
  have hr := e_506_11
  linear_combination hr

theorem publicBatchWrapper86_f9775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 51) = a (.wire 57 15) * a (.virt 11081) := by
  have c31719 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.1
  have c31720 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.1
  have c31721 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.1
  have e_506_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_12
  simp only [← c31719, ← c31720, ← c31721] at e_506_12
  have hr := e_506_12
  linear_combination hr

theorem publicBatchWrapper86_f9776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 55) = a (.wire 57 15) * a (.virt 11082) := by
  have c31722 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31723 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31724 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_13
  simp only [← c31722, ← c31723, ← c31724] at e_506_13
  have hr := e_506_13
  linear_combination hr

theorem publicBatchWrapper86_f9777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 59) = a (.wire 57 15) * a (.virt 11083) := by
  have c31725 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31726 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31727 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_14
  simp only [← c31725, ← c31726, ← c31727] at e_506_14
  have hr := e_506_14
  linear_combination hr

theorem publicBatchWrapper86_f9778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 63) = a (.wire 57 15) * a (.virt 11084) := by
  have c31728 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31729 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31730 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_15
  simp only [← c31728, ← c31729, ← c31730] at e_506_15
  have hr := e_506_15
  linear_combination hr

theorem publicBatchWrapper86_f9779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 67) = a (.wire 57 15) * a (.virt 11086) := by
  have c31731 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31732 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31733 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_16
  simp only [← c31731, ← c31732, ← c31733] at e_506_16
  have hr := e_506_16
  linear_combination hr

theorem publicBatchWrapper86_f9780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 71) = a (.wire 57 15) * a (.virt 11087) := by
  have c31734 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31735 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31736 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_17
  simp only [← c31734, ← c31735, ← c31736] at e_506_17
  have hr := e_506_17
  linear_combination hr

theorem publicBatchWrapper86_f9781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 75) = a (.wire 57 15) * a (.virt 11088) := by
  have c31737 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31738 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31739 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_18
  simp only [← c31737, ← c31738, ← c31739] at e_506_18
  have hr := e_506_18
  linear_combination hr

theorem publicBatchWrapper86_f9782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 79) = a (.wire 57 15) * a (.virt 11089) := by
  have c31740 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31741 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31742 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_19
  simp only [← c31740, ← c31741, ← c31742] at e_506_19
  have hr := e_506_19
  linear_combination hr

theorem publicBatchWrapper86_f9783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 3) = a (.wire 57 15) * a (.virt 11091) := by
  have c31743 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31744 := (publicBatchWrapper86_copies992 a h).1
  have c31745 := (publicBatchWrapper86_copies992 a h).2.1
  have e_507_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_0
  simp only [← c31743, ← c31744, ← c31745] at e_507_0
  have hr := e_507_0
  linear_combination hr

theorem publicBatchWrapper86_f9784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 7) = a (.wire 57 15) * a (.virt 11092) := by
  have c31746 := (publicBatchWrapper86_copies992 a h).2.2.1
  have c31747 := (publicBatchWrapper86_copies992 a h).2.2.2.1
  have c31748 := (publicBatchWrapper86_copies992 a h).2.2.2.2.1
  have e_507_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_1
  simp only [← c31746, ← c31747, ← c31748] at e_507_1
  have hr := e_507_1
  linear_combination hr

theorem publicBatchWrapper86_f9785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 11) = a (.wire 57 15) * a (.virt 11093) := by
  have c31749 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.1
  have c31750 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.1
  have c31751 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.1
  have e_507_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_2
  simp only [← c31749, ← c31750, ← c31751] at e_507_2
  have hr := e_507_2
  linear_combination hr

theorem publicBatchWrapper86_f9786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 15) = a (.wire 57 15) * a (.virt 11094) := by
  have c31752 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.1
  have c31753 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.1
  have c31754 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_507_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_3
  simp only [← c31752, ← c31753, ← c31754] at e_507_3
  have hr := e_507_3
  linear_combination hr

theorem publicBatchWrapper86_f9787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 19) = a (.wire 57 15) * a (.virt 11096) := by
  have c31755 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31756 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31757 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_4
  simp only [← c31755, ← c31756, ← c31757] at e_507_4
  have hr := e_507_4
  linear_combination hr

theorem publicBatchWrapper86_f9788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 23) = a (.wire 57 15) * a (.virt 11097) := by
  have c31758 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31759 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31760 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_5
  simp only [← c31758, ← c31759, ← c31760] at e_507_5
  have hr := e_507_5
  linear_combination hr

theorem publicBatchWrapper86_f9789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 27) = a (.wire 57 15) * a (.virt 11098) := by
  have c31761 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31762 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31763 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_6
  simp only [← c31761, ← c31762, ← c31763] at e_507_6
  have hr := e_507_6
  linear_combination hr

theorem publicBatchWrapper86_f9790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 31) = a (.wire 57 15) * a (.virt 11099) := by
  have c31764 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31765 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31766 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_7
  simp only [← c31764, ← c31765, ← c31766] at e_507_7
  have hr := e_507_7
  linear_combination hr

theorem publicBatchWrapper86_f9791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 35) = a (.wire 57 15) * a (.virt 11101) := by
  have c31767 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31768 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31769 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_8
  simp only [← c31767, ← c31768, ← c31769] at e_507_8
  have hr := e_507_8
  linear_combination hr

theorem publicBatchWrapper86_f9792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 39) = a (.wire 57 15) * a (.virt 11102) := by
  have c31770 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31771 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31772 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_9
  simp only [← c31770, ← c31771, ← c31772] at e_507_9
  have hr := e_507_9
  linear_combination hr

theorem publicBatchWrapper86_f9793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 43) = a (.wire 57 15) * a (.virt 11103) := by
  have c31773 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31774 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31775 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_507_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_10
  simp only [← c31773, ← c31774, ← c31775] at e_507_10
  have hr := e_507_10
  linear_combination hr

theorem publicBatchWrapper86_f9794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 47) = a (.wire 57 15) * a (.virt 11104) := by
  have c31776 := (publicBatchWrapper86_copies993 a h).1
  have c31777 := (publicBatchWrapper86_copies993 a h).2.1
  have c31778 := (publicBatchWrapper86_copies993 a h).2.2.1
  have e_507_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_11
  simp only [← c31776, ← c31777, ← c31778] at e_507_11
  have hr := e_507_11
  linear_combination hr

theorem publicBatchWrapper86_f9795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 51) = a (.wire 57 15) * a (.virt 11106) := by
  have c31779 := (publicBatchWrapper86_copies993 a h).2.2.2.1
  have c31780 := (publicBatchWrapper86_copies993 a h).2.2.2.2.1
  have c31781 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.1
  have e_507_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_12
  simp only [← c31779, ← c31780, ← c31781] at e_507_12
  have hr := e_507_12
  linear_combination hr

theorem publicBatchWrapper86_f9796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 55) = a (.wire 57 15) * a (.virt 11107) := by
  have c31782 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.1
  have c31783 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.1
  have c31784 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.1
  have e_507_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_13
  simp only [← c31782, ← c31783, ← c31784] at e_507_13
  have hr := e_507_13
  linear_combination hr

theorem publicBatchWrapper86_f9797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 59) = a (.wire 57 15) * a (.virt 11108) := by
  have c31785 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.1
  have c31786 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31787 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_14
  simp only [← c31785, ← c31786, ← c31787] at e_507_14
  have hr := e_507_14
  linear_combination hr

theorem publicBatchWrapper86_f9798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 63) = a (.wire 57 15) * a (.virt 11109) := by
  have c31788 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31789 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31790 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_15
  simp only [← c31788, ← c31789, ← c31790] at e_507_15
  have hr := e_507_15
  linear_combination hr

theorem publicBatchWrapper86_f9799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 67) = a (.wire 57 15) * a (.virt 11111) := by
  have c31791 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31792 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31793 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_16
  simp only [← c31791, ← c31792, ← c31793] at e_507_16
  have hr := e_507_16
  linear_combination hr

theorem publicBatchWrapper86_f9800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 71) = a (.wire 57 15) * a (.virt 11112) := by
  have c31794 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31795 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31796 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_17
  simp only [← c31794, ← c31795, ← c31796] at e_507_17
  have hr := e_507_17
  linear_combination hr

theorem publicBatchWrapper86_f9801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 75) = a (.wire 57 15) * a (.virt 11113) := by
  have c31797 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31798 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31799 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_18
  simp only [← c31797, ← c31798, ← c31799] at e_507_18
  have hr := e_507_18
  linear_combination hr

theorem publicBatchWrapper86_f9802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 79) = a (.wire 57 15) * a (.virt 11114) := by
  have c31800 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31801 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31802 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_19
  simp only [← c31800, ← c31801, ← c31802] at e_507_19
  have hr := e_507_19
  linear_combination hr

theorem publicBatchWrapper86_f9803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 3) = a (.wire 57 15) * a (.virt 11116) := by
  have c31803 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31804 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31805 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_0
  simp only [← c31803, ← c31804, ← c31805] at e_508_0
  have hr := e_508_0
  linear_combination hr

theorem publicBatchWrapper86_f9804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 7) = a (.wire 57 15) * a (.virt 11117) := by
  have c31806 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31807 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31808 := (publicBatchWrapper86_copies994 a h).1
  have e_508_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_1
  simp only [← c31806, ← c31807, ← c31808] at e_508_1
  have hr := e_508_1
  linear_combination hr

theorem publicBatchWrapper86_f9805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 11) = a (.wire 57 15) * a (.virt 11118) := by
  have c31809 := (publicBatchWrapper86_copies994 a h).2.1
  have c31810 := (publicBatchWrapper86_copies994 a h).2.2.1
  have c31811 := (publicBatchWrapper86_copies994 a h).2.2.2.1
  have e_508_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_2
  simp only [← c31809, ← c31810, ← c31811] at e_508_2
  have hr := e_508_2
  linear_combination hr

theorem publicBatchWrapper86_f9806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 15) = a (.wire 57 15) * a (.virt 11119) := by
  have c31812 := (publicBatchWrapper86_copies994 a h).2.2.2.2.1
  have c31813 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.1
  have c31814 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.1
  have e_508_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_3
  simp only [← c31812, ← c31813, ← c31814] at e_508_3
  have hr := e_508_3
  linear_combination hr

theorem publicBatchWrapper86_f9807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 19) = a (.wire 57 15) * a (.virt 11121) := by
  have c31815 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.1
  have c31816 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.1
  have c31817 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.1
  have e_508_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_4
  simp only [← c31815, ← c31816, ← c31817] at e_508_4
  have hr := e_508_4
  linear_combination hr

theorem publicBatchWrapper86_f9808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 23) = a (.wire 57 15) * a (.virt 11122) := by
  have c31818 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31819 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31820 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_5
  simp only [← c31818, ← c31819, ← c31820] at e_508_5
  have hr := e_508_5
  linear_combination hr

theorem publicBatchWrapper86_f9809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 27) = a (.wire 57 15) * a (.virt 11123) := by
  have c31821 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31822 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31823 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_6
  simp only [← c31821, ← c31822, ← c31823] at e_508_6
  have hr := e_508_6
  linear_combination hr

theorem publicBatchWrapper86_f9810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 31) = a (.wire 57 15) * a (.virt 11124) := by
  have c31824 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31825 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31826 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_7
  simp only [← c31824, ← c31825, ← c31826] at e_508_7
  have hr := e_508_7
  linear_combination hr

theorem publicBatchWrapper86_f9811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 35) = a (.wire 57 15) * a (.virt 11126) := by
  have c31827 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31828 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31829 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_8
  simp only [← c31827, ← c31828, ← c31829] at e_508_8
  have hr := e_508_8
  linear_combination hr

theorem publicBatchWrapper86_f9812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 39) = a (.wire 57 15) * a (.virt 11127) := by
  have c31830 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31831 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31832 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_9
  simp only [← c31830, ← c31831, ← c31832] at e_508_9
  have hr := e_508_9
  linear_combination hr

theorem publicBatchWrapper86_f9813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 43) = a (.wire 57 15) * a (.virt 11128) := by
  have c31833 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31834 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31835 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_10
  simp only [← c31833, ← c31834, ← c31835] at e_508_10
  have hr := e_508_10
  linear_combination hr

theorem publicBatchWrapper86_f9814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 47) = a (.wire 57 15) * a (.virt 11129) := by
  have c31836 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31837 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31838 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_11
  simp only [← c31836, ← c31837, ← c31838] at e_508_11
  have hr := e_508_11
  linear_combination hr

theorem publicBatchWrapper86_f9815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 51) = a (.wire 57 15) * a (.virt 11131) := by
  have c31839 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31840 := (publicBatchWrapper86_copies995 a h).1
  have c31841 := (publicBatchWrapper86_copies995 a h).2.1
  have e_508_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_12
  simp only [← c31839, ← c31840, ← c31841] at e_508_12
  have hr := e_508_12
  linear_combination hr

theorem publicBatchWrapper86_f9816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 55) = a (.wire 57 15) * a (.virt 11132) := by
  have c31842 := (publicBatchWrapper86_copies995 a h).2.2.1
  have c31843 := (publicBatchWrapper86_copies995 a h).2.2.2.1
  have c31844 := (publicBatchWrapper86_copies995 a h).2.2.2.2.1
  have e_508_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_13
  simp only [← c31842, ← c31843, ← c31844] at e_508_13
  have hr := e_508_13
  linear_combination hr

theorem publicBatchWrapper86_f9817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 59) = a (.wire 57 15) * a (.virt 11133) := by
  have c31845 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.1
  have c31846 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.1
  have c31847 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.1
  have e_508_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_14
  simp only [← c31845, ← c31846, ← c31847] at e_508_14
  have hr := e_508_14
  linear_combination hr

theorem publicBatchWrapper86_f9818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 63) = a (.wire 57 15) * a (.virt 11134) := by
  have c31848 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.1
  have c31849 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.1
  have c31850 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_508_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_15
  simp only [← c31848, ← c31849, ← c31850] at e_508_15
  have hr := e_508_15
  linear_combination hr

theorem publicBatchWrapper86_f9819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 67) = a (.wire 57 15) * a (.virt 11136) := by
  have c31851 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31852 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31853 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_16
  simp only [← c31851, ← c31852, ← c31853] at e_508_16
  have hr := e_508_16
  linear_combination hr

theorem publicBatchWrapper86_f9820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 71) = a (.wire 57 15) * a (.virt 11137) := by
  have c31854 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31855 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31856 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_17
  simp only [← c31854, ← c31855, ← c31856] at e_508_17
  have hr := e_508_17
  linear_combination hr

theorem publicBatchWrapper86_f9821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 75) = a (.wire 57 15) * a (.virt 11138) := by
  have c31857 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31858 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31859 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_18
  simp only [← c31857, ← c31858, ← c31859] at e_508_18
  have hr := e_508_18
  linear_combination hr

theorem publicBatchWrapper86_f9822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 79) = a (.wire 57 15) * a (.virt 11139) := by
  have c31860 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31861 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31862 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_19
  simp only [← c31860, ← c31861, ← c31862] at e_508_19
  have hr := e_508_19
  linear_combination hr

theorem publicBatchWrapper86_f9823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 3) = a (.wire 57 15) * a (.virt 11141) := by
  have c31863 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31864 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31865 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_0
  simp only [← c31863, ← c31864, ← c31865] at e_509_0
  have hr := e_509_0
  linear_combination hr

theorem publicBatchWrapper86_f9824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 7) = a (.wire 57 15) * a (.virt 11142) := by
  have c31866 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31867 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31868 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_1
  simp only [← c31866, ← c31867, ← c31868] at e_509_1
  have hr := e_509_1
  linear_combination hr

theorem publicBatchWrapper86_f9825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 11) = a (.wire 57 15) * a (.virt 11143) := by
  have c31869 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31870 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31871 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_509_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_2
  simp only [← c31869, ← c31870, ← c31871] at e_509_2
  have hr := e_509_2
  linear_combination hr

theorem publicBatchWrapper86_f9826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 15) = a (.wire 57 15) * a (.virt 11144) := by
  have c31872 := (publicBatchWrapper86_copies996 a h).1
  have c31873 := (publicBatchWrapper86_copies996 a h).2.1
  have c31874 := (publicBatchWrapper86_copies996 a h).2.2.1
  have e_509_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_3
  simp only [← c31872, ← c31873, ← c31874] at e_509_3
  have hr := e_509_3
  linear_combination hr

theorem publicBatchWrapper86_f9827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 19) = a (.wire 57 15) * a (.virt 11146) := by
  have c31875 := (publicBatchWrapper86_copies996 a h).2.2.2.1
  have c31876 := (publicBatchWrapper86_copies996 a h).2.2.2.2.1
  have c31877 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.1
  have e_509_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_4
  simp only [← c31875, ← c31876, ← c31877] at e_509_4
  have hr := e_509_4
  linear_combination hr

theorem publicBatchWrapper86_f9828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 23) = a (.wire 57 15) * a (.virt 11147) := by
  have c31878 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.1
  have c31879 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.1
  have c31880 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.1
  have e_509_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_5
  simp only [← c31878, ← c31879, ← c31880] at e_509_5
  have hr := e_509_5
  linear_combination hr

theorem publicBatchWrapper86_f9829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 27) = a (.wire 57 15) * a (.virt 11148) := by
  have c31881 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.1
  have c31882 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31883 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_6
  simp only [← c31881, ← c31882, ← c31883] at e_509_6
  have hr := e_509_6
  linear_combination hr

theorem publicBatchWrapper86_f9830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 31) = a (.wire 57 15) * a (.virt 11149) := by
  have c31884 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31885 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31886 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_7
  simp only [← c31884, ← c31885, ← c31886] at e_509_7
  have hr := e_509_7
  linear_combination hr

theorem publicBatchWrapper86_f9831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 35) = a (.wire 57 15) * a (.virt 11151) := by
  have c31887 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31888 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31889 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_8
  simp only [← c31887, ← c31888, ← c31889] at e_509_8
  have hr := e_509_8
  linear_combination hr

theorem publicBatchWrapper86_f9832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 39) = a (.wire 57 15) * a (.virt 11152) := by
  have c31890 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31891 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31892 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_9
  simp only [← c31890, ← c31891, ← c31892] at e_509_9
  have hr := e_509_9
  linear_combination hr

theorem publicBatchWrapper86_f9833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 43) = a (.wire 57 15) * a (.virt 11153) := by
  have c31893 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31894 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31895 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_10
  simp only [← c31893, ← c31894, ← c31895] at e_509_10
  have hr := e_509_10
  linear_combination hr

theorem publicBatchWrapper86_f9834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 47) = a (.wire 57 15) * a (.virt 11154) := by
  have c31896 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31897 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31898 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_11
  simp only [← c31896, ← c31897, ← c31898] at e_509_11
  have hr := e_509_11
  linear_combination hr

theorem publicBatchWrapper86_f9835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 51) = a (.wire 57 15) * a (.virt 11156) := by
  have c31899 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31900 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31901 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_12
  simp only [← c31899, ← c31900, ← c31901] at e_509_12
  have hr := e_509_12
  linear_combination hr

theorem publicBatchWrapper86_f9836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 55) = a (.wire 57 15) * a (.virt 11157) := by
  have c31902 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31903 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31904 := (publicBatchWrapper86_copies997 a h).1
  have e_509_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_13
  simp only [← c31902, ← c31903, ← c31904] at e_509_13
  have hr := e_509_13
  linear_combination hr

theorem publicBatchWrapper86_f9837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 59) = a (.wire 57 15) * a (.virt 11158) := by
  have c31905 := (publicBatchWrapper86_copies997 a h).2.1
  have c31906 := (publicBatchWrapper86_copies997 a h).2.2.1
  have c31907 := (publicBatchWrapper86_copies997 a h).2.2.2.1
  have e_509_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_14
  simp only [← c31905, ← c31906, ← c31907] at e_509_14
  have hr := e_509_14
  linear_combination hr

theorem publicBatchWrapper86_f9838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 63) = a (.wire 57 15) * a (.virt 11159) := by
  have c31908 := (publicBatchWrapper86_copies997 a h).2.2.2.2.1
  have c31909 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.1
  have c31910 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.1
  have e_509_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_15
  simp only [← c31908, ← c31909, ← c31910] at e_509_15
  have hr := e_509_15
  linear_combination hr

theorem publicBatchWrapper86_f9839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 67) = a (.wire 57 15) * a (.virt 11161) := by
  have c31911 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.1
  have c31912 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.1
  have c31913 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.1
  have e_509_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_16
  simp only [← c31911, ← c31912, ← c31913] at e_509_16
  have hr := e_509_16
  linear_combination hr

theorem publicBatchWrapper86_f9840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 71) = a (.wire 57 15) * a (.virt 11162) := by
  have c31914 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31915 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31916 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_17
  simp only [← c31914, ← c31915, ← c31916] at e_509_17
  have hr := e_509_17
  linear_combination hr

theorem publicBatchWrapper86_f9841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 75) = a (.wire 57 15) * a (.virt 11163) := by
  have c31917 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31918 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31919 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_18
  simp only [← c31917, ← c31918, ← c31919] at e_509_18
  have hr := e_509_18
  linear_combination hr

theorem publicBatchWrapper86_f9842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 79) = a (.wire 57 15) * a (.virt 11164) := by
  have c31920 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31921 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31922 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_19
  simp only [← c31920, ← c31921, ← c31922] at e_509_19
  have hr := e_509_19
  linear_combination hr

theorem publicBatchWrapper86_f9843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 3) = a (.wire 57 15) * a (.virt 11166) := by
  have c31923 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31924 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31925 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_0
  simp only [← c31923, ← c31924, ← c31925] at e_510_0
  have hr := e_510_0
  linear_combination hr

theorem publicBatchWrapper86_f9844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 7) = a (.wire 57 15) * a (.virt 11167) := by
  have c31926 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31927 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31928 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_1
  simp only [← c31926, ← c31927, ← c31928] at e_510_1
  have hr := e_510_1
  linear_combination hr

theorem publicBatchWrapper86_f9845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 11) = a (.wire 57 15) * a (.virt 11168) := by
  have c31929 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31930 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31931 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_2
  simp only [← c31929, ← c31930, ← c31931] at e_510_2
  have hr := e_510_2
  linear_combination hr

theorem publicBatchWrapper86_f9846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 15) = a (.wire 57 15) * a (.virt 11169) := by
  have c31932 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31933 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31934 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_3
  simp only [← c31932, ← c31933, ← c31934] at e_510_3
  have hr := e_510_3
  linear_combination hr

theorem publicBatchWrapper86_f9847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 19) = a (.wire 57 51) * a (.virt 11211) := by
  have c31935 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31936 := (publicBatchWrapper86_copies998 a h).1
  have c31937 := (publicBatchWrapper86_copies998 a h).2.1
  have e_510_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_4
  simp only [← c31935, ← c31936, ← c31937] at e_510_4
  have hr := e_510_4
  linear_combination hr

theorem publicBatchWrapper86_f9848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 23) = a (.wire 57 51) * a (.virt 11212) := by
  have c31938 := (publicBatchWrapper86_copies998 a h).2.2.1
  have c31939 := (publicBatchWrapper86_copies998 a h).2.2.2.1
  have c31940 := (publicBatchWrapper86_copies998 a h).2.2.2.2.1
  have e_510_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_5
  simp only [← c31938, ← c31939, ← c31940] at e_510_5
  have hr := e_510_5
  linear_combination hr

theorem publicBatchWrapper86_f9849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 27) = a (.wire 57 51) * a (.virt 11213) := by
  have c31941 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.1
  have c31942 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.1
  have c31943 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.1
  have e_510_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_6
  simp only [← c31941, ← c31942, ← c31943] at e_510_6
  have hr := e_510_6
  linear_combination hr

theorem publicBatchWrapper86_f9850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 31) = a (.wire 57 51) * a (.virt 11214) := by
  have c31944 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.1
  have c31945 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.1
  have c31946 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_510_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_7
  simp only [← c31944, ← c31945, ← c31946] at e_510_7
  have hr := e_510_7
  linear_combination hr

theorem publicBatchWrapper86_f9851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 35) = a (.wire 57 51) * a (.virt 11216) := by
  have c31947 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31948 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31949 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_8
  simp only [← c31947, ← c31948, ← c31949] at e_510_8
  have hr := e_510_8
  linear_combination hr

theorem publicBatchWrapper86_f9852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 39) = a (.wire 57 51) * a (.virt 11217) := by
  have c31950 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31951 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31952 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_9
  simp only [← c31950, ← c31951, ← c31952] at e_510_9
  have hr := e_510_9
  linear_combination hr

theorem publicBatchWrapper86_f9853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 43) = a (.wire 57 51) * a (.virt 11218) := by
  have c31953 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31954 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31955 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_10
  simp only [← c31953, ← c31954, ← c31955] at e_510_10
  have hr := e_510_10
  linear_combination hr

theorem publicBatchWrapper86_f9854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 47) = a (.wire 57 51) * a (.virt 11219) := by
  have c31956 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31957 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31958 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_11
  simp only [← c31956, ← c31957, ← c31958] at e_510_11
  have hr := e_510_11
  linear_combination hr

theorem publicBatchWrapper86_f9855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 51) = a (.wire 57 51) * a (.virt 11221) := by
  have c31959 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31960 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31961 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_12
  simp only [← c31959, ← c31960, ← c31961] at e_510_12
  have hr := e_510_12
  linear_combination hr

theorem publicBatchWrapper86_f9856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 55) = a (.wire 57 51) * a (.virt 11222) := by
  have c31962 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31963 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31964 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_13
  simp only [← c31962, ← c31963, ← c31964] at e_510_13
  have hr := e_510_13
  linear_combination hr

theorem publicBatchWrapper86_f9857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 59) = a (.wire 57 51) * a (.virt 11223) := by
  have c31965 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31966 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31967 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_510_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_14
  simp only [← c31965, ← c31966, ← c31967] at e_510_14
  have hr := e_510_14
  linear_combination hr

theorem publicBatchWrapper86_f9858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 63) = a (.wire 57 51) * a (.virt 11224) := by
  have c31968 := (publicBatchWrapper86_copies999 a h).1
  have c31969 := (publicBatchWrapper86_copies999 a h).2.1
  have c31970 := (publicBatchWrapper86_copies999 a h).2.2.1
  have e_510_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_15
  simp only [← c31968, ← c31969, ← c31970] at e_510_15
  have hr := e_510_15
  linear_combination hr

theorem publicBatchWrapper86_f9859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 67) = a (.wire 57 51) * a (.virt 11226) := by
  have c31971 := (publicBatchWrapper86_copies999 a h).2.2.2.1
  have c31972 := (publicBatchWrapper86_copies999 a h).2.2.2.2.1
  have c31973 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.1
  have e_510_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_16
  simp only [← c31971, ← c31972, ← c31973] at e_510_16
  have hr := e_510_16
  linear_combination hr

theorem publicBatchWrapper86_f9860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 71) = a (.wire 57 51) * a (.virt 11227) := by
  have c31974 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.1
  have c31975 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.1
  have c31976 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.1
  have e_510_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_17
  simp only [← c31974, ← c31975, ← c31976] at e_510_17
  have hr := e_510_17
  linear_combination hr

theorem publicBatchWrapper86_f9861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 75) = a (.wire 57 51) * a (.virt 11228) := by
  have c31977 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.1
  have c31978 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31979 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_18
  simp only [← c31977, ← c31978, ← c31979] at e_510_18
  have hr := e_510_18
  linear_combination hr

theorem publicBatchWrapper86_f9862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 79) = a (.wire 57 51) * a (.virt 11229) := by
  have c31980 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31981 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31982 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_19
  simp only [← c31980, ← c31981, ← c31982] at e_510_19
  have hr := e_510_19
  linear_combination hr

theorem publicBatchWrapper86_f9863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 3) = a (.wire 57 51) * a (.virt 11231) := by
  have c31983 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31984 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31985 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_0
  simp only [← c31983, ← c31984, ← c31985] at e_511_0
  have hr := e_511_0
  linear_combination hr

theorem publicBatchWrapper86_f9864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 7) = a (.wire 57 51) * a (.virt 11232) := by
  have c31986 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31987 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31988 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_1
  simp only [← c31986, ← c31987, ← c31988] at e_511_1
  have hr := e_511_1
  linear_combination hr

theorem publicBatchWrapper86_f9865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 11) = a (.wire 57 51) * a (.virt 11233) := by
  have c31989 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31990 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31991 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_2
  simp only [← c31989, ← c31990, ← c31991] at e_511_2
  have hr := e_511_2
  linear_combination hr

theorem publicBatchWrapper86_f9866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 15) = a (.wire 57 51) * a (.virt 11234) := by
  have c31992 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31993 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31994 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_3
  simp only [← c31992, ← c31993, ← c31994] at e_511_3
  have hr := e_511_3
  linear_combination hr

theorem publicBatchWrapper86_f9867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 19) = a (.wire 57 51) * a (.virt 11236) := by
  have c31995 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31996 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31997 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_4
  simp only [← c31995, ← c31996, ← c31997] at e_511_4
  have hr := e_511_4
  linear_combination hr

theorem publicBatchWrapper86_f9868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 23) = a (.wire 57 51) * a (.virt 11237) := by
  have c31998 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31999 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32000 := (publicBatchWrapper86_copies1000 a h).1
  have e_511_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_5
  simp only [← c31998, ← c31999, ← c32000] at e_511_5
  have hr := e_511_5
  linear_combination hr

theorem publicBatchWrapper86_f9869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 27) = a (.wire 57 51) * a (.virt 11238) := by
  have c32001 := (publicBatchWrapper86_copies1000 a h).2.1
  have c32002 := (publicBatchWrapper86_copies1000 a h).2.2.1
  have c32003 := (publicBatchWrapper86_copies1000 a h).2.2.2.1
  have e_511_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_6
  simp only [← c32001, ← c32002, ← c32003] at e_511_6
  have hr := e_511_6
  linear_combination hr

theorem publicBatchWrapper86_f9870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 31) = a (.wire 57 51) * a (.virt 11239) := by
  have c32004 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.1
  have c32005 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.1
  have c32006 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.1
  have e_511_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_7
  simp only [← c32004, ← c32005, ← c32006] at e_511_7
  have hr := e_511_7
  linear_combination hr

theorem publicBatchWrapper86_f9871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 35) = a (.wire 57 51) * a (.virt 11241) := by
  have c32007 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.1
  have c32008 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.1
  have c32009 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.1
  have e_511_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_8
  simp only [← c32007, ← c32008, ← c32009] at e_511_8
  have hr := e_511_8
  linear_combination hr

theorem publicBatchWrapper86_f9872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 39) = a (.wire 57 51) * a (.virt 11242) := by
  have c32010 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32011 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32012 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_9
  simp only [← c32010, ← c32011, ← c32012] at e_511_9
  have hr := e_511_9
  linear_combination hr

theorem publicBatchWrapper86_f9873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 43) = a (.wire 57 51) * a (.virt 11243) := by
  have c32013 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32014 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32015 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_10
  simp only [← c32013, ← c32014, ← c32015] at e_511_10
  have hr := e_511_10
  linear_combination hr

theorem publicBatchWrapper86_f9874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 47) = a (.wire 57 51) * a (.virt 11244) := by
  have c32016 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32017 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32018 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_11
  simp only [← c32016, ← c32017, ← c32018] at e_511_11
  have hr := e_511_11
  linear_combination hr

theorem publicBatchWrapper86_f9875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 51) = a (.wire 57 51) * a (.virt 11246) := by
  have c32019 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32020 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32021 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_12
  simp only [← c32019, ← c32020, ← c32021] at e_511_12
  have hr := e_511_12
  linear_combination hr

theorem publicBatchWrapper86_f9876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 55) = a (.wire 57 51) * a (.virt 11247) := by
  have c32022 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32023 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32024 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_13
  simp only [← c32022, ← c32023, ← c32024] at e_511_13
  have hr := e_511_13
  linear_combination hr

theorem publicBatchWrapper86_f9877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 59) = a (.wire 57 51) * a (.virt 11248) := by
  have c32025 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32026 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32027 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_14
  simp only [← c32025, ← c32026, ← c32027] at e_511_14
  have hr := e_511_14
  linear_combination hr

theorem publicBatchWrapper86_f9878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 63) = a (.wire 57 51) * a (.virt 11249) := by
  have c32028 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32029 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32030 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_15
  simp only [← c32028, ← c32029, ← c32030] at e_511_15
  have hr := e_511_15
  linear_combination hr

theorem publicBatchWrapper86_f9879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 67) = a (.wire 57 51) * a (.virt 11251) := by
  have c32031 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32032 := (publicBatchWrapper86_copies1001 a h).1
  have c32033 := (publicBatchWrapper86_copies1001 a h).2.1
  have e_511_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_16
  simp only [← c32031, ← c32032, ← c32033] at e_511_16
  have hr := e_511_16
  linear_combination hr

theorem publicBatchWrapper86_f9880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 71) = a (.wire 57 51) * a (.virt 11252) := by
  have c32034 := (publicBatchWrapper86_copies1001 a h).2.2.1
  have c32035 := (publicBatchWrapper86_copies1001 a h).2.2.2.1
  have c32036 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.1
  have e_511_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_17
  simp only [← c32034, ← c32035, ← c32036] at e_511_17
  have hr := e_511_17
  linear_combination hr

theorem publicBatchWrapper86_f9881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 75) = a (.wire 57 51) * a (.virt 11253) := by
  have c32037 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.1
  have c32038 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.1
  have c32039 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.1
  have e_511_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_18
  simp only [← c32037, ← c32038, ← c32039] at e_511_18
  have hr := e_511_18
  linear_combination hr

theorem publicBatchWrapper86_f9882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 79) = a (.wire 57 51) * a (.virt 11254) := by
  have c32040 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.1
  have c32041 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.1
  have c32042 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_511_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_19
  simp only [← c32040, ← c32041, ← c32042] at e_511_19
  have hr := e_511_19
  linear_combination hr

theorem publicBatchWrapper86_f9883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 3) = a (.wire 57 51) * a (.virt 11256) := by
  have c32043 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32044 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32045 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_0
  simp only [← c32043, ← c32044, ← c32045] at e_512_0
  have hr := e_512_0
  linear_combination hr

theorem publicBatchWrapper86_f9884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 7) = a (.wire 57 51) * a (.virt 11257) := by
  have c32046 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32047 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32048 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_1
  simp only [← c32046, ← c32047, ← c32048] at e_512_1
  have hr := e_512_1
  linear_combination hr

theorem publicBatchWrapper86_f9885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 11) = a (.wire 57 51) * a (.virt 11258) := by
  have c32049 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32050 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32051 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_2
  simp only [← c32049, ← c32050, ← c32051] at e_512_2
  have hr := e_512_2
  linear_combination hr

theorem publicBatchWrapper86_f9886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 15) = a (.wire 57 51) * a (.virt 11259) := by
  have c32052 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32053 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32054 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_3
  simp only [← c32052, ← c32053, ← c32054] at e_512_3
  have hr := e_512_3
  linear_combination hr

theorem publicBatchWrapper86_f9887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 19) = a (.wire 57 51) * a (.virt 11261) := by
  have c32055 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32056 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32057 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_4
  simp only [← c32055, ← c32056, ← c32057] at e_512_4
  have hr := e_512_4
  linear_combination hr

theorem publicBatchWrapper86_f9888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 23) = a (.wire 57 51) * a (.virt 11262) := by
  have c32058 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32059 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32060 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_5
  simp only [← c32058, ← c32059, ← c32060] at e_512_5
  have hr := e_512_5
  linear_combination hr

theorem publicBatchWrapper86_f9889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 27) = a (.wire 57 51) * a (.virt 11263) := by
  have c32061 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32062 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32063 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_512_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_6
  simp only [← c32061, ← c32062, ← c32063] at e_512_6
  have hr := e_512_6
  linear_combination hr

theorem publicBatchWrapper86_f9890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 31) = a (.wire 57 51) * a (.virt 11264) := by
  have c32064 := (publicBatchWrapper86_copies1002 a h).1
  have c32065 := (publicBatchWrapper86_copies1002 a h).2.1
  have c32066 := (publicBatchWrapper86_copies1002 a h).2.2.1
  have e_512_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_7
  simp only [← c32064, ← c32065, ← c32066] at e_512_7
  have hr := e_512_7
  linear_combination hr

theorem publicBatchWrapper86_f9891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 35) = a (.wire 57 51) * a (.virt 11266) := by
  have c32067 := (publicBatchWrapper86_copies1002 a h).2.2.2.1
  have c32068 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.1
  have c32069 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.1
  have e_512_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_8
  simp only [← c32067, ← c32068, ← c32069] at e_512_8
  have hr := e_512_8
  linear_combination hr

theorem publicBatchWrapper86_f9892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 39) = a (.wire 57 51) * a (.virt 11267) := by
  have c32070 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.1
  have c32071 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.1
  have c32072 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.1
  have e_512_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_9
  simp only [← c32070, ← c32071, ← c32072] at e_512_9
  have hr := e_512_9
  linear_combination hr

theorem publicBatchWrapper86_f9893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 43) = a (.wire 57 51) * a (.virt 11268) := by
  have c32073 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.1
  have c32074 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32075 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_10
  simp only [← c32073, ← c32074, ← c32075] at e_512_10
  have hr := e_512_10
  linear_combination hr

theorem publicBatchWrapper86_f9894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 47) = a (.wire 57 51) * a (.virt 11269) := by
  have c32076 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32077 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32078 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_11
  simp only [← c32076, ← c32077, ← c32078] at e_512_11
  have hr := e_512_11
  linear_combination hr

theorem publicBatchWrapper86_f9895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 51) = a (.wire 57 51) * a (.virt 11271) := by
  have c32079 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32080 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32081 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_12
  simp only [← c32079, ← c32080, ← c32081] at e_512_12
  have hr := e_512_12
  linear_combination hr

theorem publicBatchWrapper86_f9896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 55) = a (.wire 57 51) * a (.virt 11272) := by
  have c32082 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32083 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32084 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_13
  simp only [← c32082, ← c32083, ← c32084] at e_512_13
  have hr := e_512_13
  linear_combination hr

theorem publicBatchWrapper86_f9897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 59) = a (.wire 57 51) * a (.virt 11273) := by
  have c32085 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32086 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32087 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_14
  simp only [← c32085, ← c32086, ← c32087] at e_512_14
  have hr := e_512_14
  linear_combination hr

theorem publicBatchWrapper86_f9898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 63) = a (.wire 57 51) * a (.virt 11274) := by
  have c32088 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32089 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32090 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_15
  simp only [← c32088, ← c32089, ← c32090] at e_512_15
  have hr := e_512_15
  linear_combination hr

theorem publicBatchWrapper86_f9899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 67) = a (.wire 57 51) * a (.virt 11276) := by
  have c32091 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32092 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32093 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_16
  simp only [← c32091, ← c32092, ← c32093] at e_512_16
  have hr := e_512_16
  linear_combination hr

theorem publicBatchWrapper86_f9900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 71) = a (.wire 57 51) * a (.virt 11277) := by
  have c32094 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32095 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32096 := (publicBatchWrapper86_copies1003 a h).1
  have e_512_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_17
  simp only [← c32094, ← c32095, ← c32096] at e_512_17
  have hr := e_512_17
  linear_combination hr

theorem publicBatchWrapper86_f9901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 75) = a (.wire 57 51) * a (.virt 11278) := by
  have c32097 := (publicBatchWrapper86_copies1003 a h).2.1
  have c32098 := (publicBatchWrapper86_copies1003 a h).2.2.1
  have c32099 := (publicBatchWrapper86_copies1003 a h).2.2.2.1
  have e_512_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_18
  simp only [← c32097, ← c32098, ← c32099] at e_512_18
  have hr := e_512_18
  linear_combination hr

theorem publicBatchWrapper86_f9902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 79) = a (.wire 57 51) * a (.virt 11279) := by
  have c32100 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.1
  have c32101 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.1
  have c32102 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.1
  have e_512_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_19
  simp only [← c32100, ← c32101, ← c32102] at e_512_19
  have hr := e_512_19
  linear_combination hr

theorem publicBatchWrapper86_f9903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 3) = a (.wire 57 51) * a (.virt 11281) := by
  have c32103 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.1
  have c32104 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.1
  have c32105 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.1
  have e_513_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_0
  simp only [← c32103, ← c32104, ← c32105] at e_513_0
  have hr := e_513_0
  linear_combination hr

theorem publicBatchWrapper86_f9904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 7) = a (.wire 57 51) * a (.virt 11282) := by
  have c32106 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32107 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32108 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_1
  simp only [← c32106, ← c32107, ← c32108] at e_513_1
  have hr := e_513_1
  linear_combination hr

theorem publicBatchWrapper86_f9905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 11) = a (.wire 57 51) * a (.virt 11283) := by
  have c32109 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32110 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32111 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_2
  simp only [← c32109, ← c32110, ← c32111] at e_513_2
  have hr := e_513_2
  linear_combination hr

theorem publicBatchWrapper86_f9906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 15) = a (.wire 57 51) * a (.virt 11284) := by
  have c32112 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32113 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32114 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_3
  simp only [← c32112, ← c32113, ← c32114] at e_513_3
  have hr := e_513_3
  linear_combination hr

theorem publicBatchWrapper86_f9907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 19) = a (.wire 57 51) * a (.virt 11286) := by
  have c32115 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32116 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32117 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_4
  simp only [← c32115, ← c32116, ← c32117] at e_513_4
  have hr := e_513_4
  linear_combination hr

theorem publicBatchWrapper86_f9908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 23) = a (.wire 57 51) * a (.virt 11287) := by
  have c32118 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32119 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32120 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_5
  simp only [← c32118, ← c32119, ← c32120] at e_513_5
  have hr := e_513_5
  linear_combination hr

theorem publicBatchWrapper86_f9909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 27) = a (.wire 57 51) * a (.virt 11288) := by
  have c32121 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32122 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32123 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_6
  simp only [← c32121, ← c32122, ← c32123] at e_513_6
  have hr := e_513_6
  linear_combination hr

theorem publicBatchWrapper86_f9910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 31) = a (.wire 57 51) * a (.virt 11289) := by
  have c32124 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32125 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32126 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_7
  simp only [← c32124, ← c32125, ← c32126] at e_513_7
  have hr := e_513_7
  linear_combination hr

theorem publicBatchWrapper86_f9911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 35) = a (.wire 57 51) * a (.virt 11291) := by
  have c32127 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32128 := (publicBatchWrapper86_copies1004 a h).1
  have c32129 := (publicBatchWrapper86_copies1004 a h).2.1
  have e_513_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_8
  simp only [← c32127, ← c32128, ← c32129] at e_513_8
  have hr := e_513_8
  linear_combination hr

theorem publicBatchWrapper86_f9912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 39) = a (.wire 57 51) * a (.virt 11292) := by
  have c32130 := (publicBatchWrapper86_copies1004 a h).2.2.1
  have c32131 := (publicBatchWrapper86_copies1004 a h).2.2.2.1
  have c32132 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.1
  have e_513_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_9
  simp only [← c32130, ← c32131, ← c32132] at e_513_9
  have hr := e_513_9
  linear_combination hr

theorem publicBatchWrapper86_f9913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 43) = a (.wire 57 51) * a (.virt 11293) := by
  have c32133 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.1
  have c32134 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.1
  have c32135 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.1
  have e_513_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_10
  simp only [← c32133, ← c32134, ← c32135] at e_513_10
  have hr := e_513_10
  linear_combination hr

theorem publicBatchWrapper86_f9914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 47) = a (.wire 57 51) * a (.virt 11294) := by
  have c32136 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.1
  have c32137 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.1
  have c32138 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_513_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_11
  simp only [← c32136, ← c32137, ← c32138] at e_513_11
  have hr := e_513_11
  linear_combination hr

theorem publicBatchWrapper86_f9915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 51) = a (.wire 57 51) * a (.virt 11296) := by
  have c32139 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32140 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32141 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_12
  simp only [← c32139, ← c32140, ← c32141] at e_513_12
  have hr := e_513_12
  linear_combination hr

theorem publicBatchWrapper86_f9916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 55) = a (.wire 57 51) * a (.virt 11297) := by
  have c32142 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32143 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32144 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_13
  simp only [← c32142, ← c32143, ← c32144] at e_513_13
  have hr := e_513_13
  linear_combination hr

theorem publicBatchWrapper86_f9917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 59) = a (.wire 57 51) * a (.virt 11298) := by
  have c32145 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32146 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32147 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_14
  simp only [← c32145, ← c32146, ← c32147] at e_513_14
  have hr := e_513_14
  linear_combination hr

theorem publicBatchWrapper86_f9918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 63) = a (.wire 57 51) * a (.virt 11299) := by
  have c32148 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32149 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32150 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_15
  simp only [← c32148, ← c32149, ← c32150] at e_513_15
  have hr := e_513_15
  linear_combination hr

theorem publicBatchWrapper86_f9919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 67) = a (.wire 57 51) * a (.virt 11301) := by
  have c32151 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32152 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32153 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_16
  simp only [← c32151, ← c32152, ← c32153] at e_513_16
  have hr := e_513_16
  linear_combination hr

theorem publicBatchWrapper86_f9920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 71) = a (.wire 57 51) * a (.virt 11302) := by
  have c32154 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32155 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32156 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_17
  simp only [← c32154, ← c32155, ← c32156] at e_513_17
  have hr := e_513_17
  linear_combination hr

theorem publicBatchWrapper86_f9921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 75) = a (.wire 57 51) * a (.virt 11303) := by
  have c32157 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32158 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32159 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_513_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_18
  simp only [← c32157, ← c32158, ← c32159] at e_513_18
  have hr := e_513_18
  linear_combination hr

theorem publicBatchWrapper86_f9922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 79) = a (.wire 57 51) * a (.virt 11304) := by
  have c32160 := (publicBatchWrapper86_copies1005 a h).1
  have c32161 := (publicBatchWrapper86_copies1005 a h).2.1
  have c32162 := (publicBatchWrapper86_copies1005 a h).2.2.1
  have e_513_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_19
  simp only [← c32160, ← c32161, ← c32162] at e_513_19
  have hr := e_513_19
  linear_combination hr

theorem publicBatchWrapper86_f9923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 3) = a (.wire 57 51) * a (.virt 11306) := by
  have c32163 := (publicBatchWrapper86_copies1005 a h).2.2.2.1
  have c32164 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.1
  have c32165 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.1
  have e_514_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_0
  simp only [← c32163, ← c32164, ← c32165] at e_514_0
  have hr := e_514_0
  linear_combination hr

theorem publicBatchWrapper86_f9924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 7) = a (.wire 57 51) * a (.virt 11307) := by
  have c32166 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.1
  have c32167 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.1
  have c32168 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.1
  have e_514_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_1
  simp only [← c32166, ← c32167, ← c32168] at e_514_1
  have hr := e_514_1
  linear_combination hr

theorem publicBatchWrapper86_f9925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 11) = a (.wire 57 51) * a (.virt 11308) := by
  have c32169 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.1
  have c32170 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32171 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_2
  simp only [← c32169, ← c32170, ← c32171] at e_514_2
  have hr := e_514_2
  linear_combination hr

theorem publicBatchWrapper86_f9926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 15) = a (.wire 57 51) * a (.virt 11309) := by
  have c32172 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32173 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32174 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_3
  simp only [← c32172, ← c32173, ← c32174] at e_514_3
  have hr := e_514_3
  linear_combination hr

theorem publicBatchWrapper86_f9927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 19) = a (.wire 57 51) * a (.virt 11311) := by
  have c32175 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32176 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32177 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_4
  simp only [← c32175, ← c32176, ← c32177] at e_514_4
  have hr := e_514_4
  linear_combination hr

theorem publicBatchWrapper86_f9928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 23) = a (.wire 57 51) * a (.virt 11312) := by
  have c32178 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32179 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32180 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_5
  simp only [← c32178, ← c32179, ← c32180] at e_514_5
  have hr := e_514_5
  linear_combination hr

theorem publicBatchWrapper86_f9929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 27) = a (.wire 57 51) * a (.virt 11313) := by
  have c32181 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32182 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32183 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_6
  simp only [← c32181, ← c32182, ← c32183] at e_514_6
  have hr := e_514_6
  linear_combination hr

theorem publicBatchWrapper86_f9930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 31) = a (.wire 57 51) * a (.virt 11314) := by
  have c32184 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32185 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32186 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_7
  simp only [← c32184, ← c32185, ← c32186] at e_514_7
  have hr := e_514_7
  linear_combination hr

theorem publicBatchWrapper86_f9931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 35) = a (.wire 57 51) * a (.virt 11316) := by
  have c32187 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32188 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32189 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_8
  simp only [← c32187, ← c32188, ← c32189] at e_514_8
  have hr := e_514_8
  linear_combination hr

theorem publicBatchWrapper86_f9932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 39) = a (.wire 57 51) * a (.virt 11317) := by
  have c32190 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32191 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32192 := (publicBatchWrapper86_copies1006 a h).1
  have e_514_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_9
  simp only [← c32190, ← c32191, ← c32192] at e_514_9
  have hr := e_514_9
  linear_combination hr

theorem publicBatchWrapper86_f9933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 43) = a (.wire 57 51) * a (.virt 11318) := by
  have c32193 := (publicBatchWrapper86_copies1006 a h).2.1
  have c32194 := (publicBatchWrapper86_copies1006 a h).2.2.1
  have c32195 := (publicBatchWrapper86_copies1006 a h).2.2.2.1
  have e_514_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_10
  simp only [← c32193, ← c32194, ← c32195] at e_514_10
  have hr := e_514_10
  linear_combination hr

theorem publicBatchWrapper86_f9934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 47) = a (.wire 57 51) * a (.virt 11319) := by
  have c32196 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.1
  have c32197 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.1
  have c32198 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.1
  have e_514_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_11
  simp only [← c32196, ← c32197, ← c32198] at e_514_11
  have hr := e_514_11
  linear_combination hr

theorem publicBatchWrapper86_f9935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 51) = a (.wire 57 51) * a (.virt 11321) := by
  have c32199 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.1
  have c32200 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.1
  have c32201 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.1
  have e_514_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_12
  simp only [← c32199, ← c32200, ← c32201] at e_514_12
  have hr := e_514_12
  linear_combination hr

theorem publicBatchWrapper86_f9936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 55) = a (.wire 57 51) * a (.virt 11322) := by
  have c32202 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32203 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32204 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_13
  simp only [← c32202, ← c32203, ← c32204] at e_514_13
  have hr := e_514_13
  linear_combination hr

theorem publicBatchWrapper86_f9937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 59) = a (.wire 57 51) * a (.virt 11323) := by
  have c32205 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32206 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32207 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_14
  simp only [← c32205, ← c32206, ← c32207] at e_514_14
  have hr := e_514_14
  linear_combination hr

theorem publicBatchWrapper86_f9938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 63) = a (.wire 57 51) * a (.virt 11324) := by
  have c32208 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32209 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32210 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_15
  simp only [← c32208, ← c32209, ← c32210] at e_514_15
  have hr := e_514_15
  linear_combination hr

theorem publicBatchWrapper86_f9939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 67) = a (.wire 57 51) * a (.virt 11326) := by
  have c32211 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32212 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32213 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_16
  simp only [← c32211, ← c32212, ← c32213] at e_514_16
  have hr := e_514_16
  linear_combination hr

theorem publicBatchWrapper86_f9940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 71) = a (.wire 57 51) * a (.virt 11327) := by
  have c32214 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32215 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32216 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_17
  simp only [← c32214, ← c32215, ← c32216] at e_514_17
  have hr := e_514_17
  linear_combination hr

theorem publicBatchWrapper86_f9941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 75) = a (.wire 57 51) * a (.virt 11328) := by
  have c32217 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32218 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32219 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_18
  simp only [← c32217, ← c32218, ← c32219] at e_514_18
  have hr := e_514_18
  linear_combination hr

theorem publicBatchWrapper86_f9942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 79) = a (.wire 57 51) * a (.virt 11329) := by
  have c32220 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32221 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32222 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_19
  simp only [← c32220, ← c32221, ← c32222] at e_514_19
  have hr := e_514_19
  linear_combination hr

theorem publicBatchWrapper86_f9943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 3) = a (.wire 57 51) * a (.virt 11331) := by
  have c32223 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32224 := (publicBatchWrapper86_copies1007 a h).1
  have c32225 := (publicBatchWrapper86_copies1007 a h).2.1
  have e_515_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_0
  simp only [← c32223, ← c32224, ← c32225] at e_515_0
  have hr := e_515_0
  linear_combination hr

theorem publicBatchWrapper86_f9944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 7) = a (.wire 57 51) * a (.virt 11332) := by
  have c32226 := (publicBatchWrapper86_copies1007 a h).2.2.1
  have c32227 := (publicBatchWrapper86_copies1007 a h).2.2.2.1
  have c32228 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.1
  have e_515_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_1
  simp only [← c32226, ← c32227, ← c32228] at e_515_1
  have hr := e_515_1
  linear_combination hr

theorem publicBatchWrapper86_f9945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 11) = a (.wire 57 51) * a (.virt 11333) := by
  have c32229 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.1
  have c32230 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.1
  have c32231 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.1
  have e_515_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_2
  simp only [← c32229, ← c32230, ← c32231] at e_515_2
  have hr := e_515_2
  linear_combination hr

theorem publicBatchWrapper86_f9946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 15) = a (.wire 57 51) * a (.virt 11334) := by
  have c32232 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.1
  have c32233 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.1
  have c32234 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_515_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_3
  simp only [← c32232, ← c32233, ← c32234] at e_515_3
  have hr := e_515_3
  linear_combination hr

theorem publicBatchWrapper86_f9947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 19) = a (.wire 57 51) * a (.virt 11336) := by
  have c32235 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32236 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32237 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_4
  simp only [← c32235, ← c32236, ← c32237] at e_515_4
  have hr := e_515_4
  linear_combination hr

theorem publicBatchWrapper86_f9948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 23) = a (.wire 57 51) * a (.virt 11337) := by
  have c32238 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32239 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32240 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_5
  simp only [← c32238, ← c32239, ← c32240] at e_515_5
  have hr := e_515_5
  linear_combination hr

theorem publicBatchWrapper86_f9949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 27) = a (.wire 57 51) * a (.virt 11338) := by
  have c32241 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32242 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32243 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_6
  simp only [← c32241, ← c32242, ← c32243] at e_515_6
  have hr := e_515_6
  linear_combination hr

theorem publicBatchWrapper86_f9950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 31) = a (.wire 57 51) * a (.virt 11339) := by
  have c32244 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32245 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32246 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_7
  simp only [← c32244, ← c32245, ← c32246] at e_515_7
  have hr := e_515_7
  linear_combination hr

theorem publicBatchWrapper86_f9951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 35) = a (.wire 57 51) * a (.virt 11341) := by
  have c32247 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32248 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32249 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_8
  simp only [← c32247, ← c32248, ← c32249] at e_515_8
  have hr := e_515_8
  linear_combination hr

theorem publicBatchWrapper86_f9952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 39) = a (.wire 57 51) * a (.virt 11342) := by
  have c32250 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32251 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32252 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_9
  simp only [← c32250, ← c32251, ← c32252] at e_515_9
  have hr := e_515_9
  linear_combination hr

theorem publicBatchWrapper86_f9953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 43) = a (.wire 57 51) * a (.virt 11343) := by
  have c32253 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32254 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32255 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_515_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_10
  simp only [← c32253, ← c32254, ← c32255] at e_515_10
  have hr := e_515_10
  linear_combination hr

theorem publicBatchWrapper86_f9954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 47) = a (.wire 57 51) * a (.virt 11344) := by
  have c32256 := (publicBatchWrapper86_copies1008 a h).1
  have c32257 := (publicBatchWrapper86_copies1008 a h).2.1
  have c32258 := (publicBatchWrapper86_copies1008 a h).2.2.1
  have e_515_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_11
  simp only [← c32256, ← c32257, ← c32258] at e_515_11
  have hr := e_515_11
  linear_combination hr

theorem publicBatchWrapper86_f9955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 51) = a (.wire 57 51) * a (.virt 11346) := by
  have c32259 := (publicBatchWrapper86_copies1008 a h).2.2.2.1
  have c32260 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.1
  have c32261 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.1
  have e_515_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_12
  simp only [← c32259, ← c32260, ← c32261] at e_515_12
  have hr := e_515_12
  linear_combination hr

theorem publicBatchWrapper86_f9956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 55) = a (.wire 57 51) * a (.virt 11347) := by
  have c32262 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.1
  have c32263 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.1
  have c32264 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.1
  have e_515_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_13
  simp only [← c32262, ← c32263, ← c32264] at e_515_13
  have hr := e_515_13
  linear_combination hr

theorem publicBatchWrapper86_f9957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 59) = a (.wire 57 51) * a (.virt 11348) := by
  have c32265 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.1
  have c32266 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32267 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_14
  simp only [← c32265, ← c32266, ← c32267] at e_515_14
  have hr := e_515_14
  linear_combination hr

theorem publicBatchWrapper86_f9958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 63) = a (.wire 57 51) * a (.virt 11349) := by
  have c32268 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32269 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32270 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_15
  simp only [← c32268, ← c32269, ← c32270] at e_515_15
  have hr := e_515_15
  linear_combination hr

theorem publicBatchWrapper86_f9959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 67) = a (.wire 57 51) * a (.virt 11351) := by
  have c32271 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32272 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32273 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_16
  simp only [← c32271, ← c32272, ← c32273] at e_515_16
  have hr := e_515_16
  linear_combination hr

theorem publicBatchWrapper86_f9960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 71) = a (.wire 57 51) * a (.virt 11352) := by
  have c32274 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32275 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32276 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_17
  simp only [← c32274, ← c32275, ← c32276] at e_515_17
  have hr := e_515_17
  linear_combination hr

theorem publicBatchWrapper86_f9961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 75) = a (.wire 57 51) * a (.virt 11353) := by
  have c32277 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32278 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32279 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_18
  simp only [← c32277, ← c32278, ← c32279] at e_515_18
  have hr := e_515_18
  linear_combination hr

theorem publicBatchWrapper86_f9962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 79) = a (.wire 57 51) * a (.virt 11354) := by
  have c32280 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32281 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32282 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_19
  simp only [← c32280, ← c32281, ← c32282] at e_515_19
  have hr := e_515_19
  linear_combination hr

theorem publicBatchWrapper86_f9963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 3) = a (.wire 57 51) * a (.virt 11356) := by
  have c32283 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32284 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32285 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_0
  simp only [← c32283, ← c32284, ← c32285] at e_516_0
  have hr := e_516_0
  linear_combination hr

theorem publicBatchWrapper86_f9964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 7) = a (.wire 57 51) * a (.virt 11357) := by
  have c32286 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32287 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32288 := (publicBatchWrapper86_copies1009 a h).1
  have e_516_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_1
  simp only [← c32286, ← c32287, ← c32288] at e_516_1
  have hr := e_516_1
  linear_combination hr

theorem publicBatchWrapper86_f9965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 11) = a (.wire 57 51) * a (.virt 11358) := by
  have c32289 := (publicBatchWrapper86_copies1009 a h).2.1
  have c32290 := (publicBatchWrapper86_copies1009 a h).2.2.1
  have c32291 := (publicBatchWrapper86_copies1009 a h).2.2.2.1
  have e_516_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_2
  simp only [← c32289, ← c32290, ← c32291] at e_516_2
  have hr := e_516_2
  linear_combination hr

theorem publicBatchWrapper86_f9966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 15) = a (.wire 57 51) * a (.virt 11359) := by
  have c32292 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.1
  have c32293 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.1
  have c32294 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.1
  have e_516_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_3
  simp only [← c32292, ← c32293, ← c32294] at e_516_3
  have hr := e_516_3
  linear_combination hr

theorem publicBatchWrapper86_f9967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 19) = a (.wire 57 51) * a (.virt 11361) := by
  have c32295 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.1
  have c32296 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.1
  have c32297 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.1
  have e_516_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_4
  simp only [← c32295, ← c32296, ← c32297] at e_516_4
  have hr := e_516_4
  linear_combination hr

theorem publicBatchWrapper86_f9968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 23) = a (.wire 57 51) * a (.virt 11362) := by
  have c32298 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32299 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32300 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_5
  simp only [← c32298, ← c32299, ← c32300] at e_516_5
  have hr := e_516_5
  linear_combination hr

theorem publicBatchWrapper86_f9969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 27) = a (.wire 57 51) * a (.virt 11363) := by
  have c32301 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32302 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32303 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_6
  simp only [← c32301, ← c32302, ← c32303] at e_516_6
  have hr := e_516_6
  linear_combination hr

theorem publicBatchWrapper86_f9970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 31) = a (.wire 57 51) * a (.virt 11364) := by
  have c32304 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32305 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32306 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_7
  simp only [← c32304, ← c32305, ← c32306] at e_516_7
  have hr := e_516_7
  linear_combination hr

theorem publicBatchWrapper86_f9971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 35) = a (.wire 57 51) * a (.virt 11366) := by
  have c32307 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32308 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32309 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_8
  simp only [← c32307, ← c32308, ← c32309] at e_516_8
  have hr := e_516_8
  linear_combination hr

theorem publicBatchWrapper86_f9972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 39) = a (.wire 57 51) * a (.virt 11367) := by
  have c32310 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32311 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32312 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_9
  simp only [← c32310, ← c32311, ← c32312] at e_516_9
  have hr := e_516_9
  linear_combination hr

theorem publicBatchWrapper86_f9973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 43) = a (.wire 57 51) * a (.virt 11368) := by
  have c32313 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32314 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32315 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_10
  simp only [← c32313, ← c32314, ← c32315] at e_516_10
  have hr := e_516_10
  linear_combination hr

theorem publicBatchWrapper86_f9974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 47) = a (.wire 57 51) * a (.virt 11369) := by
  have c32316 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32317 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32318 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_11
  simp only [← c32316, ← c32317, ← c32318] at e_516_11
  have hr := e_516_11
  linear_combination hr

theorem publicBatchWrapper86_f9975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 51) = a (.wire 59 7) * a (.virt 11411) := by
  have c32319 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32320 := (publicBatchWrapper86_copies1010 a h).1
  have c32321 := (publicBatchWrapper86_copies1010 a h).2.1
  have e_516_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_12
  simp only [← c32319, ← c32320, ← c32321] at e_516_12
  have hr := e_516_12
  linear_combination hr

theorem publicBatchWrapper86_f9976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 55) = a (.wire 59 7) * a (.virt 11412) := by
  have c32322 := (publicBatchWrapper86_copies1010 a h).2.2.1
  have c32323 := (publicBatchWrapper86_copies1010 a h).2.2.2.1
  have c32324 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.1
  have e_516_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_13
  simp only [← c32322, ← c32323, ← c32324] at e_516_13
  have hr := e_516_13
  linear_combination hr

theorem publicBatchWrapper86_f9977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 59) = a (.wire 59 7) * a (.virt 11413) := by
  have c32325 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.1
  have c32326 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.1
  have c32327 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.1
  have e_516_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_14
  simp only [← c32325, ← c32326, ← c32327] at e_516_14
  have hr := e_516_14
  linear_combination hr

theorem publicBatchWrapper86_f9978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 63) = a (.wire 59 7) * a (.virt 11414) := by
  have c32328 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.1
  have c32329 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.1
  have c32330 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_516_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_15
  simp only [← c32328, ← c32329, ← c32330] at e_516_15
  have hr := e_516_15
  linear_combination hr

theorem publicBatchWrapper86_f9979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 67) = a (.wire 59 7) * a (.virt 11416) := by
  have c32331 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32332 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32333 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_16
  simp only [← c32331, ← c32332, ← c32333] at e_516_16
  have hr := e_516_16
  linear_combination hr

theorem publicBatchWrapper86_f9980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 71) = a (.wire 59 7) * a (.virt 11417) := by
  have c32334 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32335 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32336 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_17
  simp only [← c32334, ← c32335, ← c32336] at e_516_17
  have hr := e_516_17
  linear_combination hr

theorem publicBatchWrapper86_f9981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 75) = a (.wire 59 7) * a (.virt 11418) := by
  have c32337 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32338 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32339 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_18
  simp only [← c32337, ← c32338, ← c32339] at e_516_18
  have hr := e_516_18
  linear_combination hr

theorem publicBatchWrapper86_f9982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 79) = a (.wire 59 7) * a (.virt 11419) := by
  have c32340 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32341 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32342 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_19
  simp only [← c32340, ← c32341, ← c32342] at e_516_19
  have hr := e_516_19
  linear_combination hr

theorem publicBatchWrapper86_f9983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 3) = a (.wire 59 7) * a (.virt 11421) := by
  have c32343 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32344 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32345 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_0
  simp only [← c32343, ← c32344, ← c32345] at e_517_0
  have hr := e_517_0
  linear_combination hr

theorem publicBatchWrapper86_f9984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 7) = a (.wire 59 7) * a (.virt 11422) := by
  have c32346 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32347 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32348 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_1
  simp only [← c32346, ← c32347, ← c32348] at e_517_1
  have hr := e_517_1
  linear_combination hr

theorem publicBatchWrapper86_f9985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 11) = a (.wire 59 7) * a (.virt 11423) := by
  have c32349 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32350 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32351 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_517_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_2
  simp only [← c32349, ← c32350, ← c32351] at e_517_2
  have hr := e_517_2
  linear_combination hr

theorem publicBatchWrapper86_f9986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 15) = a (.wire 59 7) * a (.virt 11424) := by
  have c32352 := (publicBatchWrapper86_copies1011 a h).1
  have c32353 := (publicBatchWrapper86_copies1011 a h).2.1
  have c32354 := (publicBatchWrapper86_copies1011 a h).2.2.1
  have e_517_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_3
  simp only [← c32352, ← c32353, ← c32354] at e_517_3
  have hr := e_517_3
  linear_combination hr

theorem publicBatchWrapper86_f9987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 19) = a (.wire 59 7) * a (.virt 11426) := by
  have c32355 := (publicBatchWrapper86_copies1011 a h).2.2.2.1
  have c32356 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.1
  have c32357 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.1
  have e_517_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_4
  simp only [← c32355, ← c32356, ← c32357] at e_517_4
  have hr := e_517_4
  linear_combination hr

theorem publicBatchWrapper86_f9988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 23) = a (.wire 59 7) * a (.virt 11427) := by
  have c32358 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.1
  have c32359 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.1
  have c32360 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.1
  have e_517_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_5
  simp only [← c32358, ← c32359, ← c32360] at e_517_5
  have hr := e_517_5
  linear_combination hr

theorem publicBatchWrapper86_f9989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 27) = a (.wire 59 7) * a (.virt 11428) := by
  have c32361 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.1
  have c32362 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32363 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_6
  simp only [← c32361, ← c32362, ← c32363] at e_517_6
  have hr := e_517_6
  linear_combination hr

theorem publicBatchWrapper86_f9990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 31) = a (.wire 59 7) * a (.virt 11429) := by
  have c32364 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32365 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32366 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_7
  simp only [← c32364, ← c32365, ← c32366] at e_517_7
  have hr := e_517_7
  linear_combination hr

theorem publicBatchWrapper86_f9991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 35) = a (.wire 59 7) * a (.virt 11431) := by
  have c32367 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32368 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32369 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_8
  simp only [← c32367, ← c32368, ← c32369] at e_517_8
  have hr := e_517_8
  linear_combination hr

theorem publicBatchWrapper86_f9992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 39) = a (.wire 59 7) * a (.virt 11432) := by
  have c32370 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32371 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32372 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_9
  simp only [← c32370, ← c32371, ← c32372] at e_517_9
  have hr := e_517_9
  linear_combination hr

theorem publicBatchWrapper86_f9993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 43) = a (.wire 59 7) * a (.virt 11433) := by
  have c32373 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32374 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32375 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_10
  simp only [← c32373, ← c32374, ← c32375] at e_517_10
  have hr := e_517_10
  linear_combination hr

theorem publicBatchWrapper86_f9994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 47) = a (.wire 59 7) * a (.virt 11434) := by
  have c32376 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32377 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32378 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_11
  simp only [← c32376, ← c32377, ← c32378] at e_517_11
  have hr := e_517_11
  linear_combination hr

theorem publicBatchWrapper86_f9995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 51) = a (.wire 59 7) * a (.virt 11436) := by
  have c32379 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32380 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32381 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_12
  simp only [← c32379, ← c32380, ← c32381] at e_517_12
  have hr := e_517_12
  linear_combination hr

theorem publicBatchWrapper86_f9996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 55) = a (.wire 59 7) * a (.virt 11437) := by
  have c32382 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32383 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32384 := (publicBatchWrapper86_copies1012 a h).1
  have e_517_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_13
  simp only [← c32382, ← c32383, ← c32384] at e_517_13
  have hr := e_517_13
  linear_combination hr

theorem publicBatchWrapper86_f9997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 59) = a (.wire 59 7) * a (.virt 11438) := by
  have c32385 := (publicBatchWrapper86_copies1012 a h).2.1
  have c32386 := (publicBatchWrapper86_copies1012 a h).2.2.1
  have c32387 := (publicBatchWrapper86_copies1012 a h).2.2.2.1
  have e_517_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_14
  simp only [← c32385, ← c32386, ← c32387] at e_517_14
  have hr := e_517_14
  linear_combination hr

theorem publicBatchWrapper86_f9998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 63) = a (.wire 59 7) * a (.virt 11439) := by
  have c32388 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.1
  have c32389 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.1
  have c32390 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.1
  have e_517_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_15
  simp only [← c32388, ← c32389, ← c32390] at e_517_15
  have hr := e_517_15
  linear_combination hr

theorem publicBatchWrapper86_f9999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 67) = a (.wire 59 7) * a (.virt 11441) := by
  have c32391 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.1
  have c32392 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.1
  have c32393 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.1
  have e_517_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_16
  simp only [← c32391, ← c32392, ← c32393] at e_517_16
  have hr := e_517_16
  linear_combination hr

theorem publicBatchWrapper86_f10000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 71) = a (.wire 59 7) * a (.virt 11442) := by
  have c32394 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32395 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32396 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_17
  simp only [← c32394, ← c32395, ← c32396] at e_517_17
  have hr := e_517_17
  linear_combination hr

theorem publicBatchWrapper86_f10001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 75) = a (.wire 59 7) * a (.virt 11443) := by
  have c32397 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32398 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32399 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_18
  simp only [← c32397, ← c32398, ← c32399] at e_517_18
  have hr := e_517_18
  linear_combination hr

theorem publicBatchWrapper86_f10002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 79) = a (.wire 59 7) * a (.virt 11444) := by
  have c32400 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32401 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32402 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_19
  simp only [← c32400, ← c32401, ← c32402] at e_517_19
  have hr := e_517_19
  linear_combination hr

theorem publicBatchWrapper86_f10003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 3) = a (.wire 59 7) * a (.virt 11446) := by
  have c32403 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32404 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32405 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_0
  simp only [← c32403, ← c32404, ← c32405] at e_518_0
  have hr := e_518_0
  linear_combination hr

theorem publicBatchWrapper86_f10004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 7) = a (.wire 59 7) * a (.virt 11447) := by
  have c32406 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32407 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32408 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_1
  simp only [← c32406, ← c32407, ← c32408] at e_518_1
  have hr := e_518_1
  linear_combination hr

theorem publicBatchWrapper86_f10005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 11) = a (.wire 59 7) * a (.virt 11448) := by
  have c32409 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32410 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32411 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_2
  simp only [← c32409, ← c32410, ← c32411] at e_518_2
  have hr := e_518_2
  linear_combination hr

theorem publicBatchWrapper86_f10006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 15) = a (.wire 59 7) * a (.virt 11449) := by
  have c32412 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32413 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32414 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_3
  simp only [← c32412, ← c32413, ← c32414] at e_518_3
  have hr := e_518_3
  linear_combination hr

theorem publicBatchWrapper86_f10007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 19) = a (.wire 59 7) * a (.virt 11451) := by
  have c32415 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32416 := (publicBatchWrapper86_copies1013 a h).1
  have c32417 := (publicBatchWrapper86_copies1013 a h).2.1
  have e_518_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_4
  simp only [← c32415, ← c32416, ← c32417] at e_518_4
  have hr := e_518_4
  linear_combination hr

theorem publicBatchWrapper86_f10008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 23) = a (.wire 59 7) * a (.virt 11452) := by
  have c32418 := (publicBatchWrapper86_copies1013 a h).2.2.1
  have c32419 := (publicBatchWrapper86_copies1013 a h).2.2.2.1
  have c32420 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.1
  have e_518_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_5
  simp only [← c32418, ← c32419, ← c32420] at e_518_5
  have hr := e_518_5
  linear_combination hr

theorem publicBatchWrapper86_f10009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 27) = a (.wire 59 7) * a (.virt 11453) := by
  have c32421 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.1
  have c32422 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.1
  have c32423 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.1
  have e_518_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_6
  simp only [← c32421, ← c32422, ← c32423] at e_518_6
  have hr := e_518_6
  linear_combination hr

theorem publicBatchWrapper86_f10010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 31) = a (.wire 59 7) * a (.virt 11454) := by
  have c32424 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.1
  have c32425 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.1
  have c32426 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_518_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_7
  simp only [← c32424, ← c32425, ← c32426] at e_518_7
  have hr := e_518_7
  linear_combination hr

theorem publicBatchWrapper86_f10011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 35) = a (.wire 59 7) * a (.virt 11456) := by
  have c32427 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32428 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32429 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_8
  simp only [← c32427, ← c32428, ← c32429] at e_518_8
  have hr := e_518_8
  linear_combination hr

theorem publicBatchWrapper86_f10012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 39) = a (.wire 59 7) * a (.virt 11457) := by
  have c32430 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32431 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32432 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_9
  simp only [← c32430, ← c32431, ← c32432] at e_518_9
  have hr := e_518_9
  linear_combination hr

theorem publicBatchWrapper86_f10013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 43) = a (.wire 59 7) * a (.virt 11458) := by
  have c32433 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32434 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32435 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_10
  simp only [← c32433, ← c32434, ← c32435] at e_518_10
  have hr := e_518_10
  linear_combination hr

theorem publicBatchWrapper86_f10014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 47) = a (.wire 59 7) * a (.virt 11459) := by
  have c32436 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32437 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32438 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_11
  simp only [← c32436, ← c32437, ← c32438] at e_518_11
  have hr := e_518_11
  linear_combination hr

theorem publicBatchWrapper86_f10015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 51) = a (.wire 59 7) * a (.virt 11461) := by
  have c32439 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32440 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32441 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_12
  simp only [← c32439, ← c32440, ← c32441] at e_518_12
  have hr := e_518_12
  linear_combination hr

theorem publicBatchWrapper86_f10016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 55) = a (.wire 59 7) * a (.virt 11462) := by
  have c32442 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32443 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32444 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_13
  simp only [← c32442, ← c32443, ← c32444] at e_518_13
  have hr := e_518_13
  linear_combination hr

theorem publicBatchWrapper86_f10017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 59) = a (.wire 59 7) * a (.virt 11463) := by
  have c32445 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32446 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32447 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_518_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_14
  simp only [← c32445, ← c32446, ← c32447] at e_518_14
  have hr := e_518_14
  linear_combination hr

theorem publicBatchWrapper86_f10018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 63) = a (.wire 59 7) * a (.virt 11464) := by
  have c32448 := (publicBatchWrapper86_copies1014 a h).1
  have c32449 := (publicBatchWrapper86_copies1014 a h).2.1
  have c32450 := (publicBatchWrapper86_copies1014 a h).2.2.1
  have e_518_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_15
  simp only [← c32448, ← c32449, ← c32450] at e_518_15
  have hr := e_518_15
  linear_combination hr

theorem publicBatchWrapper86_f10019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 67) = a (.wire 59 7) * a (.virt 11466) := by
  have c32451 := (publicBatchWrapper86_copies1014 a h).2.2.2.1
  have c32452 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.1
  have c32453 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.1
  have e_518_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_16
  simp only [← c32451, ← c32452, ← c32453] at e_518_16
  have hr := e_518_16
  linear_combination hr

theorem publicBatchWrapper86_f10020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 71) = a (.wire 59 7) * a (.virt 11467) := by
  have c32454 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.1
  have c32455 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.1
  have c32456 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.1
  have e_518_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_17
  simp only [← c32454, ← c32455, ← c32456] at e_518_17
  have hr := e_518_17
  linear_combination hr

theorem publicBatchWrapper86_f10021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 75) = a (.wire 59 7) * a (.virt 11468) := by
  have c32457 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.1
  have c32458 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32459 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_18
  simp only [← c32457, ← c32458, ← c32459] at e_518_18
  have hr := e_518_18
  linear_combination hr

theorem publicBatchWrapper86_f10022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 79) = a (.wire 59 7) * a (.virt 11469) := by
  have c32460 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32461 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32462 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_19
  simp only [← c32460, ← c32461, ← c32462] at e_518_19
  have hr := e_518_19
  linear_combination hr

theorem publicBatchWrapper86_f10023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 3) = a (.wire 59 7) * a (.virt 11471) := by
  have c32463 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32464 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32465 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_0
  simp only [← c32463, ← c32464, ← c32465] at e_519_0
  have hr := e_519_0
  linear_combination hr

theorem publicBatchWrapper86_f10024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 7) = a (.wire 59 7) * a (.virt 11472) := by
  have c32466 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32467 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32468 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_1
  simp only [← c32466, ← c32467, ← c32468] at e_519_1
  have hr := e_519_1
  linear_combination hr

theorem publicBatchWrapper86_f10025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 11) = a (.wire 59 7) * a (.virt 11473) := by
  have c32469 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32470 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32471 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_2
  simp only [← c32469, ← c32470, ← c32471] at e_519_2
  have hr := e_519_2
  linear_combination hr

theorem publicBatchWrapper86_f10026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 15) = a (.wire 59 7) * a (.virt 11474) := by
  have c32472 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32473 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32474 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_3
  simp only [← c32472, ← c32473, ← c32474] at e_519_3
  have hr := e_519_3
  linear_combination hr

theorem publicBatchWrapper86_f10027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 19) = a (.wire 59 7) * a (.virt 11476) := by
  have c32475 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32476 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32477 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_4
  simp only [← c32475, ← c32476, ← c32477] at e_519_4
  have hr := e_519_4
  linear_combination hr

theorem publicBatchWrapper86_f10028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 23) = a (.wire 59 7) * a (.virt 11477) := by
  have c32478 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32479 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32480 := (publicBatchWrapper86_copies1015 a h).1
  have e_519_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_5
  simp only [← c32478, ← c32479, ← c32480] at e_519_5
  have hr := e_519_5
  linear_combination hr

theorem publicBatchWrapper86_f10029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 27) = a (.wire 59 7) * a (.virt 11478) := by
  have c32481 := (publicBatchWrapper86_copies1015 a h).2.1
  have c32482 := (publicBatchWrapper86_copies1015 a h).2.2.1
  have c32483 := (publicBatchWrapper86_copies1015 a h).2.2.2.1
  have e_519_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_6
  simp only [← c32481, ← c32482, ← c32483] at e_519_6
  have hr := e_519_6
  linear_combination hr

theorem publicBatchWrapper86_f10030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 31) = a (.wire 59 7) * a (.virt 11479) := by
  have c32484 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.1
  have c32485 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.1
  have c32486 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.1
  have e_519_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_7
  simp only [← c32484, ← c32485, ← c32486] at e_519_7
  have hr := e_519_7
  linear_combination hr

theorem publicBatchWrapper86_f10031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 35) = a (.wire 59 7) * a (.virt 11481) := by
  have c32487 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.1
  have c32488 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.1
  have c32489 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.1
  have e_519_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_8
  simp only [← c32487, ← c32488, ← c32489] at e_519_8
  have hr := e_519_8
  linear_combination hr

theorem publicBatchWrapper86_f10032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 39) = a (.wire 59 7) * a (.virt 11482) := by
  have c32490 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32491 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32492 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_9
  simp only [← c32490, ← c32491, ← c32492] at e_519_9
  have hr := e_519_9
  linear_combination hr

theorem publicBatchWrapper86_f10033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 43) = a (.wire 59 7) * a (.virt 11483) := by
  have c32493 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32494 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32495 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_10
  simp only [← c32493, ← c32494, ← c32495] at e_519_10
  have hr := e_519_10
  linear_combination hr

theorem publicBatchWrapper86_f10034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 47) = a (.wire 59 7) * a (.virt 11484) := by
  have c32496 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32497 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32498 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_11
  simp only [← c32496, ← c32497, ← c32498] at e_519_11
  have hr := e_519_11
  linear_combination hr

theorem publicBatchWrapper86_f10035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 51) = a (.wire 59 7) * a (.virt 11486) := by
  have c32499 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32500 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32501 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_12
  simp only [← c32499, ← c32500, ← c32501] at e_519_12
  have hr := e_519_12
  linear_combination hr

theorem publicBatchWrapper86_f10036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 55) = a (.wire 59 7) * a (.virt 11487) := by
  have c32502 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32503 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32504 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_13
  simp only [← c32502, ← c32503, ← c32504] at e_519_13
  have hr := e_519_13
  linear_combination hr

theorem publicBatchWrapper86_f10037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 59) = a (.wire 59 7) * a (.virt 11488) := by
  have c32505 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32506 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32507 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_14
  simp only [← c32505, ← c32506, ← c32507] at e_519_14
  have hr := e_519_14
  linear_combination hr

theorem publicBatchWrapper86_f10038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 63) = a (.wire 59 7) * a (.virt 11489) := by
  have c32508 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32509 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32510 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_15
  simp only [← c32508, ← c32509, ← c32510] at e_519_15
  have hr := e_519_15
  linear_combination hr

theorem publicBatchWrapper86_f10039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 67) = a (.wire 59 7) * a (.virt 11491) := by
  have c32511 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32512 := (publicBatchWrapper86_copies1016 a h).1
  have c32513 := (publicBatchWrapper86_copies1016 a h).2.1
  have e_519_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_16
  simp only [← c32511, ← c32512, ← c32513] at e_519_16
  have hr := e_519_16
  linear_combination hr

theorem publicBatchWrapper86_f10040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 71) = a (.wire 59 7) * a (.virt 11492) := by
  have c32514 := (publicBatchWrapper86_copies1016 a h).2.2.1
  have c32515 := (publicBatchWrapper86_copies1016 a h).2.2.2.1
  have c32516 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.1
  have e_519_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_17
  simp only [← c32514, ← c32515, ← c32516] at e_519_17
  have hr := e_519_17
  linear_combination hr

theorem publicBatchWrapper86_f10041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 75) = a (.wire 59 7) * a (.virt 11493) := by
  have c32517 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.1
  have c32518 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.1
  have c32519 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.1
  have e_519_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_18
  simp only [← c32517, ← c32518, ← c32519] at e_519_18
  have hr := e_519_18
  linear_combination hr

theorem publicBatchWrapper86_f10042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 79) = a (.wire 59 7) * a (.virt 11494) := by
  have c32520 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.1
  have c32521 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.1
  have c32522 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_519_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_19
  simp only [← c32520, ← c32521, ← c32522] at e_519_19
  have hr := e_519_19
  linear_combination hr

theorem publicBatchWrapper86_f10043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 3) = a (.wire 59 7) * a (.virt 11496) := by
  have c32523 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32524 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32525 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_0
  simp only [← c32523, ← c32524, ← c32525] at e_520_0
  have hr := e_520_0
  linear_combination hr

theorem publicBatchWrapper86_f10044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 7) = a (.wire 59 7) * a (.virt 11497) := by
  have c32526 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32527 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32528 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_1
  simp only [← c32526, ← c32527, ← c32528] at e_520_1
  have hr := e_520_1
  linear_combination hr

theorem publicBatchWrapper86_f10045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 11) = a (.wire 59 7) * a (.virt 11498) := by
  have c32529 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32530 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32531 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_2
  simp only [← c32529, ← c32530, ← c32531] at e_520_2
  have hr := e_520_2
  linear_combination hr

theorem publicBatchWrapper86_f10046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 15) = a (.wire 59 7) * a (.virt 11499) := by
  have c32532 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32533 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32534 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_3
  simp only [← c32532, ← c32533, ← c32534] at e_520_3
  have hr := e_520_3
  linear_combination hr

theorem publicBatchWrapper86_f10047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 19) = a (.wire 59 7) * a (.virt 11501) := by
  have c32535 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32536 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32537 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_4
  simp only [← c32535, ← c32536, ← c32537] at e_520_4
  have hr := e_520_4
  linear_combination hr

theorem publicBatchWrapper86_f10048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 23) = a (.wire 59 7) * a (.virt 11502) := by
  have c32538 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32539 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32540 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_5
  simp only [← c32538, ← c32539, ← c32540] at e_520_5
  have hr := e_520_5
  linear_combination hr

theorem publicBatchWrapper86_f10049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 27) = a (.wire 59 7) * a (.virt 11503) := by
  have c32541 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32542 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32543 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_520_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_6
  simp only [← c32541, ← c32542, ← c32543] at e_520_6
  have hr := e_520_6
  linear_combination hr

theorem publicBatchWrapper86_f10050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 31) = a (.wire 59 7) * a (.virt 11504) := by
  have c32544 := (publicBatchWrapper86_copies1017 a h).1
  have c32545 := (publicBatchWrapper86_copies1017 a h).2.1
  have c32546 := (publicBatchWrapper86_copies1017 a h).2.2.1
  have e_520_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_7
  simp only [← c32544, ← c32545, ← c32546] at e_520_7
  have hr := e_520_7
  linear_combination hr

theorem publicBatchWrapper86_f10051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 35) = a (.wire 59 7) * a (.virt 11506) := by
  have c32547 := (publicBatchWrapper86_copies1017 a h).2.2.2.1
  have c32548 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.1
  have c32549 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.1
  have e_520_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_8
  simp only [← c32547, ← c32548, ← c32549] at e_520_8
  have hr := e_520_8
  linear_combination hr

theorem publicBatchWrapper86_f10052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 39) = a (.wire 59 7) * a (.virt 11507) := by
  have c32550 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.1
  have c32551 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.1
  have c32552 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.1
  have e_520_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_9
  simp only [← c32550, ← c32551, ← c32552] at e_520_9
  have hr := e_520_9
  linear_combination hr

theorem publicBatchWrapper86_f10053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 43) = a (.wire 59 7) * a (.virt 11508) := by
  have c32553 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.1
  have c32554 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32555 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_10
  simp only [← c32553, ← c32554, ← c32555] at e_520_10
  have hr := e_520_10
  linear_combination hr

theorem publicBatchWrapper86_f10054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 47) = a (.wire 59 7) * a (.virt 11509) := by
  have c32556 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32557 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32558 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_11
  simp only [← c32556, ← c32557, ← c32558] at e_520_11
  have hr := e_520_11
  linear_combination hr

theorem publicBatchWrapper86_f10055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 51) = a (.wire 59 7) * a (.virt 11511) := by
  have c32559 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32560 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32561 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_12
  simp only [← c32559, ← c32560, ← c32561] at e_520_12
  have hr := e_520_12
  linear_combination hr

theorem publicBatchWrapper86_f10056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 55) = a (.wire 59 7) * a (.virt 11512) := by
  have c32562 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32563 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32564 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_13
  simp only [← c32562, ← c32563, ← c32564] at e_520_13
  have hr := e_520_13
  linear_combination hr

theorem publicBatchWrapper86_f10057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 59) = a (.wire 59 7) * a (.virt 11513) := by
  have c32565 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32566 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32567 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_14
  simp only [← c32565, ← c32566, ← c32567] at e_520_14
  have hr := e_520_14
  linear_combination hr

theorem publicBatchWrapper86_f10058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 63) = a (.wire 59 7) * a (.virt 11514) := by
  have c32568 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32569 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32570 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_15
  simp only [← c32568, ← c32569, ← c32570] at e_520_15
  have hr := e_520_15
  linear_combination hr

theorem publicBatchWrapper86_f10059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 67) = a (.wire 59 7) * a (.virt 11516) := by
  have c32571 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32572 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32573 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_16
  simp only [← c32571, ← c32572, ← c32573] at e_520_16
  have hr := e_520_16
  linear_combination hr

theorem publicBatchWrapper86_f10060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 71) = a (.wire 59 7) * a (.virt 11517) := by
  have c32574 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32575 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32576 := (publicBatchWrapper86_copies1018 a h).1
  have e_520_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_17
  simp only [← c32574, ← c32575, ← c32576] at e_520_17
  have hr := e_520_17
  linear_combination hr

theorem publicBatchWrapper86_f10061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 75) = a (.wire 59 7) * a (.virt 11518) := by
  have c32577 := (publicBatchWrapper86_copies1018 a h).2.1
  have c32578 := (publicBatchWrapper86_copies1018 a h).2.2.1
  have c32579 := (publicBatchWrapper86_copies1018 a h).2.2.2.1
  have e_520_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_18
  simp only [← c32577, ← c32578, ← c32579] at e_520_18
  have hr := e_520_18
  linear_combination hr

theorem publicBatchWrapper86_f10062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 79) = a (.wire 59 7) * a (.virt 11519) := by
  have c32580 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.1
  have c32581 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.1
  have c32582 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.1
  have e_520_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_19
  simp only [← c32580, ← c32581, ← c32582] at e_520_19
  have hr := e_520_19
  linear_combination hr

theorem publicBatchWrapper86_f10063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 3) = a (.wire 59 7) * a (.virt 11521) := by
  have c32583 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.1
  have c32584 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.1
  have c32585 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.1
  have e_521_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_0
  simp only [← c32583, ← c32584, ← c32585] at e_521_0
  have hr := e_521_0
  linear_combination hr

theorem publicBatchWrapper86_f10064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 7) = a (.wire 59 7) * a (.virt 11522) := by
  have c32586 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32587 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32588 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_1
  simp only [← c32586, ← c32587, ← c32588] at e_521_1
  have hr := e_521_1
  linear_combination hr

theorem publicBatchWrapper86_f10065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 11) = a (.wire 59 7) * a (.virt 11523) := by
  have c32589 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32590 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32591 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_2
  simp only [← c32589, ← c32590, ← c32591] at e_521_2
  have hr := e_521_2
  linear_combination hr

theorem publicBatchWrapper86_f10066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 15) = a (.wire 59 7) * a (.virt 11524) := by
  have c32592 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32593 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32594 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_3
  simp only [← c32592, ← c32593, ← c32594] at e_521_3
  have hr := e_521_3
  linear_combination hr

theorem publicBatchWrapper86_f10067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 19) = a (.wire 59 7) * a (.virt 11526) := by
  have c32595 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32596 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32597 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_4
  simp only [← c32595, ← c32596, ← c32597] at e_521_4
  have hr := e_521_4
  linear_combination hr

theorem publicBatchWrapper86_f10068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 23) = a (.wire 59 7) * a (.virt 11527) := by
  have c32598 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32599 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32600 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_5
  simp only [← c32598, ← c32599, ← c32600] at e_521_5
  have hr := e_521_5
  linear_combination hr

theorem publicBatchWrapper86_f10069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 27) = a (.wire 59 7) * a (.virt 11528) := by
  have c32601 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32602 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32603 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_6
  simp only [← c32601, ← c32602, ← c32603] at e_521_6
  have hr := e_521_6
  linear_combination hr

theorem publicBatchWrapper86_f10070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 31) = a (.wire 59 7) * a (.virt 11529) := by
  have c32604 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32605 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32606 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_7
  simp only [← c32604, ← c32605, ← c32606] at e_521_7
  have hr := e_521_7
  linear_combination hr

theorem publicBatchWrapper86_f10071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 35) = a (.wire 59 7) * a (.virt 11531) := by
  have c32607 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32608 := (publicBatchWrapper86_copies1019 a h).1
  have c32609 := (publicBatchWrapper86_copies1019 a h).2.1
  have e_521_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_8
  simp only [← c32607, ← c32608, ← c32609] at e_521_8
  have hr := e_521_8
  linear_combination hr

theorem publicBatchWrapper86_f10072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 39) = a (.wire 59 7) * a (.virt 11532) := by
  have c32610 := (publicBatchWrapper86_copies1019 a h).2.2.1
  have c32611 := (publicBatchWrapper86_copies1019 a h).2.2.2.1
  have c32612 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.1
  have e_521_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_9
  simp only [← c32610, ← c32611, ← c32612] at e_521_9
  have hr := e_521_9
  linear_combination hr

theorem publicBatchWrapper86_f10073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 43) = a (.wire 59 7) * a (.virt 11533) := by
  have c32613 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.1
  have c32614 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.1
  have c32615 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.1
  have e_521_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_10
  simp only [← c32613, ← c32614, ← c32615] at e_521_10
  have hr := e_521_10
  linear_combination hr

theorem publicBatchWrapper86_f10074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 47) = a (.wire 59 7) * a (.virt 11534) := by
  have c32616 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.1
  have c32617 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.1
  have c32618 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_521_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_11
  simp only [← c32616, ← c32617, ← c32618] at e_521_11
  have hr := e_521_11
  linear_combination hr

theorem publicBatchWrapper86_f10075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 51) = a (.wire 59 7) * a (.virt 11536) := by
  have c32619 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32620 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32621 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_12
  simp only [← c32619, ← c32620, ← c32621] at e_521_12
  have hr := e_521_12
  linear_combination hr

theorem publicBatchWrapper86_f10076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 55) = a (.wire 59 7) * a (.virt 11537) := by
  have c32622 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32623 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32624 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_13
  simp only [← c32622, ← c32623, ← c32624] at e_521_13
  have hr := e_521_13
  linear_combination hr

theorem publicBatchWrapper86_f10077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 59) = a (.wire 59 7) * a (.virt 11538) := by
  have c32625 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32626 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32627 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_14
  simp only [← c32625, ← c32626, ← c32627] at e_521_14
  have hr := e_521_14
  linear_combination hr

theorem publicBatchWrapper86_f10078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 63) = a (.wire 59 7) * a (.virt 11539) := by
  have c32628 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32629 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32630 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_15
  simp only [← c32628, ← c32629, ← c32630] at e_521_15
  have hr := e_521_15
  linear_combination hr

theorem publicBatchWrapper86_f10079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 67) = a (.wire 59 7) * a (.virt 11541) := by
  have c32631 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32632 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32633 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_16
  simp only [← c32631, ← c32632, ← c32633] at e_521_16
  have hr := e_521_16
  linear_combination hr

theorem publicBatchWrapper86_f10080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 71) = a (.wire 59 7) * a (.virt 11542) := by
  have c32634 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32635 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32636 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_17
  simp only [← c32634, ← c32635, ← c32636] at e_521_17
  have hr := e_521_17
  linear_combination hr

theorem publicBatchWrapper86_f10081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 75) = a (.wire 59 7) * a (.virt 11543) := by
  have c32637 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32638 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32639 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_521_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_18
  simp only [← c32637, ← c32638, ← c32639] at e_521_18
  have hr := e_521_18
  linear_combination hr

theorem publicBatchWrapper86_f10082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 79) = a (.wire 59 7) * a (.virt 11544) := by
  have c32640 := (publicBatchWrapper86_copies1020 a h).1
  have c32641 := (publicBatchWrapper86_copies1020 a h).2.1
  have c32642 := (publicBatchWrapper86_copies1020 a h).2.2.1
  have e_521_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_19
  simp only [← c32640, ← c32641, ← c32642] at e_521_19
  have hr := e_521_19
  linear_combination hr

theorem publicBatchWrapper86_f10083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 3) = a (.wire 59 7) * a (.virt 11546) := by
  have c32643 := (publicBatchWrapper86_copies1020 a h).2.2.2.1
  have c32644 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.1
  have c32645 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.1
  have e_522_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_0
  simp only [← c32643, ← c32644, ← c32645] at e_522_0
  have hr := e_522_0
  linear_combination hr

theorem publicBatchWrapper86_f10084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 7) = a (.wire 59 7) * a (.virt 11547) := by
  have c32646 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.1
  have c32647 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.1
  have c32648 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.1
  have e_522_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_1
  simp only [← c32646, ← c32647, ← c32648] at e_522_1
  have hr := e_522_1
  linear_combination hr

theorem publicBatchWrapper86_f10085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 11) = a (.wire 59 7) * a (.virt 11548) := by
  have c32649 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.1
  have c32650 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32651 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_2
  simp only [← c32649, ← c32650, ← c32651] at e_522_2
  have hr := e_522_2
  linear_combination hr

theorem publicBatchWrapper86_f10086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 15) = a (.wire 59 7) * a (.virt 11549) := by
  have c32652 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32653 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32654 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_3
  simp only [← c32652, ← c32653, ← c32654] at e_522_3
  have hr := e_522_3
  linear_combination hr

theorem publicBatchWrapper86_f10087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 19) = a (.wire 59 7) * a (.virt 11551) := by
  have c32655 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32656 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32657 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_4
  simp only [← c32655, ← c32656, ← c32657] at e_522_4
  have hr := e_522_4
  linear_combination hr

theorem publicBatchWrapper86_f10088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 23) = a (.wire 59 7) * a (.virt 11552) := by
  have c32658 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32659 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32660 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_5
  simp only [← c32658, ← c32659, ← c32660] at e_522_5
  have hr := e_522_5
  linear_combination hr

theorem publicBatchWrapper86_f10089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 27) = a (.wire 59 7) * a (.virt 11553) := by
  have c32661 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32662 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32663 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_6
  simp only [← c32661, ← c32662, ← c32663] at e_522_6
  have hr := e_522_6
  linear_combination hr

theorem publicBatchWrapper86_f10090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 31) = a (.wire 59 7) * a (.virt 11554) := by
  have c32664 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32665 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32666 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_7
  simp only [← c32664, ← c32665, ← c32666] at e_522_7
  have hr := e_522_7
  linear_combination hr

theorem publicBatchWrapper86_f10091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 35) = a (.wire 59 7) * a (.virt 11556) := by
  have c32667 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32668 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32669 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_8
  simp only [← c32667, ← c32668, ← c32669] at e_522_8
  have hr := e_522_8
  linear_combination hr

theorem publicBatchWrapper86_f10092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 39) = a (.wire 59 7) * a (.virt 11557) := by
  have c32670 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32671 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32672 := (publicBatchWrapper86_copies1021 a h).1
  have e_522_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_9
  simp only [← c32670, ← c32671, ← c32672] at e_522_9
  have hr := e_522_9
  linear_combination hr

theorem publicBatchWrapper86_f10093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 43) = a (.wire 59 7) * a (.virt 11558) := by
  have c32673 := (publicBatchWrapper86_copies1021 a h).2.1
  have c32674 := (publicBatchWrapper86_copies1021 a h).2.2.1
  have c32675 := (publicBatchWrapper86_copies1021 a h).2.2.2.1
  have e_522_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_10
  simp only [← c32673, ← c32674, ← c32675] at e_522_10
  have hr := e_522_10
  linear_combination hr

theorem publicBatchWrapper86_f10094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 47) = a (.wire 59 7) * a (.virt 11559) := by
  have c32676 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.1
  have c32677 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.1
  have c32678 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.1
  have e_522_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_11
  simp only [← c32676, ← c32677, ← c32678] at e_522_11
  have hr := e_522_11
  linear_combination hr

theorem publicBatchWrapper86_f10095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 51) = a (.wire 59 7) * a (.virt 11561) := by
  have c32679 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.1
  have c32680 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.1
  have c32681 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.1
  have e_522_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_12
  simp only [← c32679, ← c32680, ← c32681] at e_522_12
  have hr := e_522_12
  linear_combination hr

theorem publicBatchWrapper86_f10096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 55) = a (.wire 59 7) * a (.virt 11562) := by
  have c32682 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32683 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32684 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_13
  simp only [← c32682, ← c32683, ← c32684] at e_522_13
  have hr := e_522_13
  linear_combination hr

theorem publicBatchWrapper86_f10097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 59) = a (.wire 59 7) * a (.virt 11563) := by
  have c32685 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32686 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32687 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_14
  simp only [← c32685, ← c32686, ← c32687] at e_522_14
  have hr := e_522_14
  linear_combination hr

theorem publicBatchWrapper86_f10098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 63) = a (.wire 59 7) * a (.virt 11564) := by
  have c32688 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32689 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32690 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_15
  simp only [← c32688, ← c32689, ← c32690] at e_522_15
  have hr := e_522_15
  linear_combination hr

theorem publicBatchWrapper86_f10099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 67) = a (.wire 59 7) * a (.virt 11566) := by
  have c32691 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32692 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32693 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_16
  simp only [← c32691, ← c32692, ← c32693] at e_522_16
  have hr := e_522_16
  linear_combination hr

theorem publicBatchWrapper86_f10100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 71) = a (.wire 59 7) * a (.virt 11567) := by
  have c32694 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32695 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32696 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_17
  simp only [← c32694, ← c32695, ← c32696] at e_522_17
  have hr := e_522_17
  linear_combination hr

theorem publicBatchWrapper86_f10101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 75) = a (.wire 59 7) * a (.virt 11568) := by
  have c32697 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32698 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32699 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_18
  simp only [← c32697, ← c32698, ← c32699] at e_522_18
  have hr := e_522_18
  linear_combination hr

theorem publicBatchWrapper86_f10102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 79) = a (.wire 59 7) * a (.virt 11569) := by
  have c32700 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32701 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32702 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_19
  simp only [← c32700, ← c32701, ← c32702] at e_522_19
  have hr := e_522_19
  linear_combination hr

theorem publicBatchWrapper86_f10103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 3) = a (.wire 59 43) * a (.virt 11611) := by
  have c32703 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32704 := (publicBatchWrapper86_copies1022 a h).1
  have c32705 := (publicBatchWrapper86_copies1022 a h).2.1
  have e_523_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_0
  simp only [← c32703, ← c32704, ← c32705] at e_523_0
  have hr := e_523_0
  linear_combination hr

theorem publicBatchWrapper86_f10104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 7) = a (.wire 59 43) * a (.virt 11612) := by
  have c32706 := (publicBatchWrapper86_copies1022 a h).2.2.1
  have c32707 := (publicBatchWrapper86_copies1022 a h).2.2.2.1
  have c32708 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.1
  have e_523_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_1
  simp only [← c32706, ← c32707, ← c32708] at e_523_1
  have hr := e_523_1
  linear_combination hr

theorem publicBatchWrapper86_f10105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 11) = a (.wire 59 43) * a (.virt 11613) := by
  have c32709 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.1
  have c32710 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.1
  have c32711 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.1
  have e_523_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_2
  simp only [← c32709, ← c32710, ← c32711] at e_523_2
  have hr := e_523_2
  linear_combination hr

theorem publicBatchWrapper86_f10106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 15) = a (.wire 59 43) * a (.virt 11614) := by
  have c32712 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.1
  have c32713 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.1
  have c32714 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_523_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_3
  simp only [← c32712, ← c32713, ← c32714] at e_523_3
  have hr := e_523_3
  linear_combination hr

theorem publicBatchWrapper86_f10107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 19) = a (.wire 59 43) * a (.virt 11616) := by
  have c32715 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32716 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32717 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_4
  simp only [← c32715, ← c32716, ← c32717] at e_523_4
  have hr := e_523_4
  linear_combination hr

theorem publicBatchWrapper86_f10108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 23) = a (.wire 59 43) * a (.virt 11617) := by
  have c32718 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32719 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32720 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_5
  simp only [← c32718, ← c32719, ← c32720] at e_523_5
  have hr := e_523_5
  linear_combination hr

theorem publicBatchWrapper86_f10109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 27) = a (.wire 59 43) * a (.virt 11618) := by
  have c32721 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32722 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32723 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_6
  simp only [← c32721, ← c32722, ← c32723] at e_523_6
  have hr := e_523_6
  linear_combination hr

theorem publicBatchWrapper86_f10110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 31) = a (.wire 59 43) * a (.virt 11619) := by
  have c32724 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32725 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32726 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_7
  simp only [← c32724, ← c32725, ← c32726] at e_523_7
  have hr := e_523_7
  linear_combination hr

theorem publicBatchWrapper86_f10111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 35) = a (.wire 59 43) * a (.virt 11621) := by
  have c32727 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32728 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32729 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_8
  simp only [← c32727, ← c32728, ← c32729] at e_523_8
  have hr := e_523_8
  linear_combination hr

theorem publicBatchWrapper86_f10112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 39) = a (.wire 59 43) * a (.virt 11622) := by
  have c32730 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32731 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32732 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_9
  simp only [← c32730, ← c32731, ← c32732] at e_523_9
  have hr := e_523_9
  linear_combination hr

theorem publicBatchWrapper86_f10113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 43) = a (.wire 59 43) * a (.virt 11623) := by
  have c32733 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32734 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32735 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_523_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_10
  simp only [← c32733, ← c32734, ← c32735] at e_523_10
  have hr := e_523_10
  linear_combination hr

theorem publicBatchWrapper86_f10114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 47) = a (.wire 59 43) * a (.virt 11624) := by
  have c32736 := (publicBatchWrapper86_copies1023 a h).1
  have c32737 := (publicBatchWrapper86_copies1023 a h).2.1
  have c32738 := (publicBatchWrapper86_copies1023 a h).2.2.1
  have e_523_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_11
  simp only [← c32736, ← c32737, ← c32738] at e_523_11
  have hr := e_523_11
  linear_combination hr

theorem publicBatchWrapper86_f10115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 51) = a (.wire 59 43) * a (.virt 11626) := by
  have c32739 := (publicBatchWrapper86_copies1023 a h).2.2.2.1
  have c32740 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.1
  have c32741 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.1
  have e_523_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_12
  simp only [← c32739, ← c32740, ← c32741] at e_523_12
  have hr := e_523_12
  linear_combination hr

theorem publicBatchWrapper86_f10116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 55) = a (.wire 59 43) * a (.virt 11627) := by
  have c32742 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.1
  have c32743 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.1
  have c32744 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.1
  have e_523_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_13
  simp only [← c32742, ← c32743, ← c32744] at e_523_13
  have hr := e_523_13
  linear_combination hr

theorem publicBatchWrapper86_f10117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 59) = a (.wire 59 43) * a (.virt 11628) := by
  have c32745 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.1
  have c32746 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32747 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_14
  simp only [← c32745, ← c32746, ← c32747] at e_523_14
  have hr := e_523_14
  linear_combination hr

theorem publicBatchWrapper86_f10118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 63) = a (.wire 59 43) * a (.virt 11629) := by
  have c32748 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32749 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32750 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_15
  simp only [← c32748, ← c32749, ← c32750] at e_523_15
  have hr := e_523_15
  linear_combination hr

theorem publicBatchWrapper86_f10119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 67) = a (.wire 59 43) * a (.virt 11631) := by
  have c32751 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32752 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32753 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_16
  simp only [← c32751, ← c32752, ← c32753] at e_523_16
  have hr := e_523_16
  linear_combination hr

theorem publicBatchWrapper86_f10120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 71) = a (.wire 59 43) * a (.virt 11632) := by
  have c32754 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32755 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32756 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_17
  simp only [← c32754, ← c32755, ← c32756] at e_523_17
  have hr := e_523_17
  linear_combination hr

theorem publicBatchWrapper86_f10121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 75) = a (.wire 59 43) * a (.virt 11633) := by
  have c32757 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32758 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32759 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_18
  simp only [← c32757, ← c32758, ← c32759] at e_523_18
  have hr := e_523_18
  linear_combination hr

theorem publicBatchWrapper86_f10122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 79) = a (.wire 59 43) * a (.virt 11634) := by
  have c32760 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32761 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32762 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_19
  simp only [← c32760, ← c32761, ← c32762] at e_523_19
  have hr := e_523_19
  linear_combination hr

theorem publicBatchWrapper86_f10123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 3) = a (.wire 59 43) * a (.virt 11636) := by
  have c32763 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32764 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32765 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_0
  simp only [← c32763, ← c32764, ← c32765] at e_524_0
  have hr := e_524_0
  linear_combination hr

theorem publicBatchWrapper86_f10124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 7) = a (.wire 59 43) * a (.virt 11637) := by
  have c32766 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32767 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32768 := (publicBatchWrapper86_copies1024 a h).1
  have e_524_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_1
  simp only [← c32766, ← c32767, ← c32768] at e_524_1
  have hr := e_524_1
  linear_combination hr

theorem publicBatchWrapper86_f10125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 11) = a (.wire 59 43) * a (.virt 11638) := by
  have c32769 := (publicBatchWrapper86_copies1024 a h).2.1
  have c32770 := (publicBatchWrapper86_copies1024 a h).2.2.1
  have c32771 := (publicBatchWrapper86_copies1024 a h).2.2.2.1
  have e_524_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_2
  simp only [← c32769, ← c32770, ← c32771] at e_524_2
  have hr := e_524_2
  linear_combination hr

theorem publicBatchWrapper86_f10126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 15) = a (.wire 59 43) * a (.virt 11639) := by
  have c32772 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.1
  have c32773 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.1
  have c32774 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.1
  have e_524_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_3
  simp only [← c32772, ← c32773, ← c32774] at e_524_3
  have hr := e_524_3
  linear_combination hr

theorem publicBatchWrapper86_f10127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 19) = a (.wire 59 43) * a (.virt 11641) := by
  have c32775 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.1
  have c32776 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.1
  have c32777 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.1
  have e_524_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_4
  simp only [← c32775, ← c32776, ← c32777] at e_524_4
  have hr := e_524_4
  linear_combination hr

theorem publicBatchWrapper86_f10128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 23) = a (.wire 59 43) * a (.virt 11642) := by
  have c32778 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32779 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32780 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_5
  simp only [← c32778, ← c32779, ← c32780] at e_524_5
  have hr := e_524_5
  linear_combination hr

theorem publicBatchWrapper86_f10129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 27) = a (.wire 59 43) * a (.virt 11643) := by
  have c32781 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32782 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32783 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_6
  simp only [← c32781, ← c32782, ← c32783] at e_524_6
  have hr := e_524_6
  linear_combination hr

theorem publicBatchWrapper86_f10130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 31) = a (.wire 59 43) * a (.virt 11644) := by
  have c32784 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32785 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32786 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_7
  simp only [← c32784, ← c32785, ← c32786] at e_524_7
  have hr := e_524_7
  linear_combination hr

theorem publicBatchWrapper86_f10131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 35) = a (.wire 59 43) * a (.virt 11646) := by
  have c32787 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32788 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32789 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_8
  simp only [← c32787, ← c32788, ← c32789] at e_524_8
  have hr := e_524_8
  linear_combination hr

theorem publicBatchWrapper86_f10132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 39) = a (.wire 59 43) * a (.virt 11647) := by
  have c32790 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32791 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32792 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_9
  simp only [← c32790, ← c32791, ← c32792] at e_524_9
  have hr := e_524_9
  linear_combination hr

theorem publicBatchWrapper86_f10133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 43) = a (.wire 59 43) * a (.virt 11648) := by
  have c32793 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32794 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32795 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_10
  simp only [← c32793, ← c32794, ← c32795] at e_524_10
  have hr := e_524_10
  linear_combination hr

theorem publicBatchWrapper86_f10134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 47) = a (.wire 59 43) * a (.virt 11649) := by
  have c32796 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32797 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32798 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_11
  simp only [← c32796, ← c32797, ← c32798] at e_524_11
  have hr := e_524_11
  linear_combination hr

theorem publicBatchWrapper86_f10135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 51) = a (.wire 59 43) * a (.virt 11651) := by
  have c32799 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32800 := (publicBatchWrapper86_copies1025 a h).1
  have c32801 := (publicBatchWrapper86_copies1025 a h).2.1
  have e_524_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_12
  simp only [← c32799, ← c32800, ← c32801] at e_524_12
  have hr := e_524_12
  linear_combination hr

theorem publicBatchWrapper86_f10136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 55) = a (.wire 59 43) * a (.virt 11652) := by
  have c32802 := (publicBatchWrapper86_copies1025 a h).2.2.1
  have c32803 := (publicBatchWrapper86_copies1025 a h).2.2.2.1
  have c32804 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.1
  have e_524_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_13
  simp only [← c32802, ← c32803, ← c32804] at e_524_13
  have hr := e_524_13
  linear_combination hr

theorem publicBatchWrapper86_f10137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 59) = a (.wire 59 43) * a (.virt 11653) := by
  have c32805 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.1
  have c32806 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.1
  have c32807 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.1
  have e_524_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_14
  simp only [← c32805, ← c32806, ← c32807] at e_524_14
  have hr := e_524_14
  linear_combination hr

theorem publicBatchWrapper86_f10138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 63) = a (.wire 59 43) * a (.virt 11654) := by
  have c32808 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.1
  have c32809 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.1
  have c32810 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_524_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_15
  simp only [← c32808, ← c32809, ← c32810] at e_524_15
  have hr := e_524_15
  linear_combination hr

theorem publicBatchWrapper86_f10139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 67) = a (.wire 59 43) * a (.virt 11656) := by
  have c32811 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32812 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32813 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_16
  simp only [← c32811, ← c32812, ← c32813] at e_524_16
  have hr := e_524_16
  linear_combination hr

theorem publicBatchWrapper86_f10140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 71) = a (.wire 59 43) * a (.virt 11657) := by
  have c32814 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32815 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32816 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_17
  simp only [← c32814, ← c32815, ← c32816] at e_524_17
  have hr := e_524_17
  linear_combination hr

theorem publicBatchWrapper86_f10141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 75) = a (.wire 59 43) * a (.virt 11658) := by
  have c32817 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32818 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32819 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_18
  simp only [← c32817, ← c32818, ← c32819] at e_524_18
  have hr := e_524_18
  linear_combination hr

theorem publicBatchWrapper86_f10142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 79) = a (.wire 59 43) * a (.virt 11659) := by
  have c32820 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32821 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32822 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_19
  simp only [← c32820, ← c32821, ← c32822] at e_524_19
  have hr := e_524_19
  linear_combination hr

theorem publicBatchWrapper86_f10143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 3) = a (.wire 59 43) * a (.virt 11661) := by
  have c32823 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32824 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32825 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_0
  simp only [← c32823, ← c32824, ← c32825] at e_525_0
  have hr := e_525_0
  linear_combination hr

theorem publicBatchWrapper86_f10144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 7) = a (.wire 59 43) * a (.virt 11662) := by
  have c32826 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32827 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32828 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_1
  simp only [← c32826, ← c32827, ← c32828] at e_525_1
  have hr := e_525_1
  linear_combination hr

theorem publicBatchWrapper86_f10145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 11) = a (.wire 59 43) * a (.virt 11663) := by
  have c32829 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32830 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32831 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_525_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_2
  simp only [← c32829, ← c32830, ← c32831] at e_525_2
  have hr := e_525_2
  linear_combination hr

theorem publicBatchWrapper86_f10146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 15) = a (.wire 59 43) * a (.virt 11664) := by
  have c32832 := (publicBatchWrapper86_copies1026 a h).1
  have c32833 := (publicBatchWrapper86_copies1026 a h).2.1
  have c32834 := (publicBatchWrapper86_copies1026 a h).2.2.1
  have e_525_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_3
  simp only [← c32832, ← c32833, ← c32834] at e_525_3
  have hr := e_525_3
  linear_combination hr

theorem publicBatchWrapper86_f10147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 19) = a (.wire 59 43) * a (.virt 11666) := by
  have c32835 := (publicBatchWrapper86_copies1026 a h).2.2.2.1
  have c32836 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.1
  have c32837 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.1
  have e_525_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_4
  simp only [← c32835, ← c32836, ← c32837] at e_525_4
  have hr := e_525_4
  linear_combination hr

theorem publicBatchWrapper86_f10148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 23) = a (.wire 59 43) * a (.virt 11667) := by
  have c32838 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.1
  have c32839 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.1
  have c32840 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.1
  have e_525_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_5
  simp only [← c32838, ← c32839, ← c32840] at e_525_5
  have hr := e_525_5
  linear_combination hr

theorem publicBatchWrapper86_f10149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 27) = a (.wire 59 43) * a (.virt 11668) := by
  have c32841 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.1
  have c32842 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32843 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_6
  simp only [← c32841, ← c32842, ← c32843] at e_525_6
  have hr := e_525_6
  linear_combination hr

theorem publicBatchWrapper86_f10150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 31) = a (.wire 59 43) * a (.virt 11669) := by
  have c32844 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32845 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32846 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_7
  simp only [← c32844, ← c32845, ← c32846] at e_525_7
  have hr := e_525_7
  linear_combination hr

theorem publicBatchWrapper86_f10151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 35) = a (.wire 59 43) * a (.virt 11671) := by
  have c32847 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32848 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32849 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_8
  simp only [← c32847, ← c32848, ← c32849] at e_525_8
  have hr := e_525_8
  linear_combination hr

theorem publicBatchWrapper86_f10152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 39) = a (.wire 59 43) * a (.virt 11672) := by
  have c32850 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32851 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32852 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_9
  simp only [← c32850, ← c32851, ← c32852] at e_525_9
  have hr := e_525_9
  linear_combination hr

theorem publicBatchWrapper86_f10153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 43) = a (.wire 59 43) * a (.virt 11673) := by
  have c32853 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32854 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32855 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_10
  simp only [← c32853, ← c32854, ← c32855] at e_525_10
  have hr := e_525_10
  linear_combination hr

theorem publicBatchWrapper86_f10154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 47) = a (.wire 59 43) * a (.virt 11674) := by
  have c32856 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32857 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32858 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_11
  simp only [← c32856, ← c32857, ← c32858] at e_525_11
  have hr := e_525_11
  linear_combination hr

theorem publicBatchWrapper86_f10155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 51) = a (.wire 59 43) * a (.virt 11676) := by
  have c32859 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32860 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32861 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_12
  simp only [← c32859, ← c32860, ← c32861] at e_525_12
  have hr := e_525_12
  linear_combination hr

theorem publicBatchWrapper86_f10156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 55) = a (.wire 59 43) * a (.virt 11677) := by
  have c32862 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32863 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32864 := (publicBatchWrapper86_copies1027 a h).1
  have e_525_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_13
  simp only [← c32862, ← c32863, ← c32864] at e_525_13
  have hr := e_525_13
  linear_combination hr

theorem publicBatchWrapper86_f10157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 59) = a (.wire 59 43) * a (.virt 11678) := by
  have c32865 := (publicBatchWrapper86_copies1027 a h).2.1
  have c32866 := (publicBatchWrapper86_copies1027 a h).2.2.1
  have c32867 := (publicBatchWrapper86_copies1027 a h).2.2.2.1
  have e_525_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_14
  simp only [← c32865, ← c32866, ← c32867] at e_525_14
  have hr := e_525_14
  linear_combination hr

theorem publicBatchWrapper86_f10158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 63) = a (.wire 59 43) * a (.virt 11679) := by
  have c32868 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.1
  have c32869 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.1
  have c32870 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.1
  have e_525_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_15
  simp only [← c32868, ← c32869, ← c32870] at e_525_15
  have hr := e_525_15
  linear_combination hr

theorem publicBatchWrapper86_f10159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 67) = a (.wire 59 43) * a (.virt 11681) := by
  have c32871 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.1
  have c32872 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.1
  have c32873 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.1
  have e_525_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_16
  simp only [← c32871, ← c32872, ← c32873] at e_525_16
  have hr := e_525_16
  linear_combination hr

theorem publicBatchWrapper86_f10160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 71) = a (.wire 59 43) * a (.virt 11682) := by
  have c32874 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32875 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32876 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_17
  simp only [← c32874, ← c32875, ← c32876] at e_525_17
  have hr := e_525_17
  linear_combination hr

theorem publicBatchWrapper86_f10161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 75) = a (.wire 59 43) * a (.virt 11683) := by
  have c32877 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32878 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32879 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_18
  simp only [← c32877, ← c32878, ← c32879] at e_525_18
  have hr := e_525_18
  linear_combination hr

theorem publicBatchWrapper86_f10162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 79) = a (.wire 59 43) * a (.virt 11684) := by
  have c32880 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32881 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32882 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_19
  simp only [← c32880, ← c32881, ← c32882] at e_525_19
  have hr := e_525_19
  linear_combination hr

theorem publicBatchWrapper86_f10163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 3) = a (.wire 59 43) * a (.virt 11686) := by
  have c32883 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32884 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32885 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_0
  simp only [← c32883, ← c32884, ← c32885] at e_526_0
  have hr := e_526_0
  linear_combination hr

theorem publicBatchWrapper86_f10164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 7) = a (.wire 59 43) * a (.virt 11687) := by
  have c32886 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32887 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32888 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_1
  simp only [← c32886, ← c32887, ← c32888] at e_526_1
  have hr := e_526_1
  linear_combination hr

theorem publicBatchWrapper86_f10165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 11) = a (.wire 59 43) * a (.virt 11688) := by
  have c32889 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32890 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32891 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_2
  simp only [← c32889, ← c32890, ← c32891] at e_526_2
  have hr := e_526_2
  linear_combination hr

theorem publicBatchWrapper86_f10166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 15) = a (.wire 59 43) * a (.virt 11689) := by
  have c32892 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32893 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32894 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_3
  simp only [← c32892, ← c32893, ← c32894] at e_526_3
  have hr := e_526_3
  linear_combination hr

theorem publicBatchWrapper86_f10167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 19) = a (.wire 59 43) * a (.virt 11691) := by
  have c32895 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32896 := (publicBatchWrapper86_copies1028 a h).1
  have c32897 := (publicBatchWrapper86_copies1028 a h).2.1
  have e_526_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_4
  simp only [← c32895, ← c32896, ← c32897] at e_526_4
  have hr := e_526_4
  linear_combination hr

theorem publicBatchWrapper86_f10168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 23) = a (.wire 59 43) * a (.virt 11692) := by
  have c32898 := (publicBatchWrapper86_copies1028 a h).2.2.1
  have c32899 := (publicBatchWrapper86_copies1028 a h).2.2.2.1
  have c32900 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.1
  have e_526_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_5
  simp only [← c32898, ← c32899, ← c32900] at e_526_5
  have hr := e_526_5
  linear_combination hr

theorem publicBatchWrapper86_f10169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 27) = a (.wire 59 43) * a (.virt 11693) := by
  have c32901 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.1
  have c32902 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.1
  have c32903 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.1
  have e_526_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_6
  simp only [← c32901, ← c32902, ← c32903] at e_526_6
  have hr := e_526_6
  linear_combination hr

theorem publicBatchWrapper86_f10170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 31) = a (.wire 59 43) * a (.virt 11694) := by
  have c32904 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.1
  have c32905 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.1
  have c32906 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_526_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_7
  simp only [← c32904, ← c32905, ← c32906] at e_526_7
  have hr := e_526_7
  linear_combination hr

theorem publicBatchWrapper86_f10171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 35) = a (.wire 59 43) * a (.virt 11696) := by
  have c32907 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32908 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32909 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_8
  simp only [← c32907, ← c32908, ← c32909] at e_526_8
  have hr := e_526_8
  linear_combination hr

theorem publicBatchWrapper86_f10172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 39) = a (.wire 59 43) * a (.virt 11697) := by
  have c32910 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32911 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32912 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_9
  simp only [← c32910, ← c32911, ← c32912] at e_526_9
  have hr := e_526_9
  linear_combination hr

theorem publicBatchWrapper86_f10173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 43) = a (.wire 59 43) * a (.virt 11698) := by
  have c32913 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32914 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32915 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_10
  simp only [← c32913, ← c32914, ← c32915] at e_526_10
  have hr := e_526_10
  linear_combination hr

theorem publicBatchWrapper86_f10174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 47) = a (.wire 59 43) * a (.virt 11699) := by
  have c32916 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32917 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32918 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_11
  simp only [← c32916, ← c32917, ← c32918] at e_526_11
  have hr := e_526_11
  linear_combination hr

theorem publicBatchWrapper86_f10175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 51) = a (.wire 59 43) * a (.virt 11701) := by
  have c32919 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32920 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32921 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_12
  simp only [← c32919, ← c32920, ← c32921] at e_526_12
  have hr := e_526_12
  linear_combination hr

theorem publicBatchWrapper86_f10176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 55) = a (.wire 59 43) * a (.virt 11702) := by
  have c32922 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32923 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32924 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_13
  simp only [← c32922, ← c32923, ← c32924] at e_526_13
  have hr := e_526_13
  linear_combination hr

theorem publicBatchWrapper86_f10177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 59) = a (.wire 59 43) * a (.virt 11703) := by
  have c32925 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32926 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32927 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_526_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_14
  simp only [← c32925, ← c32926, ← c32927] at e_526_14
  have hr := e_526_14
  linear_combination hr

theorem publicBatchWrapper86_f10178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 63) = a (.wire 59 43) * a (.virt 11704) := by
  have c32928 := (publicBatchWrapper86_copies1029 a h).1
  have c32929 := (publicBatchWrapper86_copies1029 a h).2.1
  have c32930 := (publicBatchWrapper86_copies1029 a h).2.2.1
  have e_526_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_15
  simp only [← c32928, ← c32929, ← c32930] at e_526_15
  have hr := e_526_15
  linear_combination hr

theorem publicBatchWrapper86_f10179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 67) = a (.wire 59 43) * a (.virt 11706) := by
  have c32931 := (publicBatchWrapper86_copies1029 a h).2.2.2.1
  have c32932 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.1
  have c32933 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.1
  have e_526_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_16
  simp only [← c32931, ← c32932, ← c32933] at e_526_16
  have hr := e_526_16
  linear_combination hr

theorem publicBatchWrapper86_f10180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 71) = a (.wire 59 43) * a (.virt 11707) := by
  have c32934 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.1
  have c32935 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.1
  have c32936 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.1
  have e_526_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_17
  simp only [← c32934, ← c32935, ← c32936] at e_526_17
  have hr := e_526_17
  linear_combination hr

theorem publicBatchWrapper86_f10181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 75) = a (.wire 59 43) * a (.virt 11708) := by
  have c32937 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.1
  have c32938 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32939 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_18
  simp only [← c32937, ← c32938, ← c32939] at e_526_18
  have hr := e_526_18
  linear_combination hr

theorem publicBatchWrapper86_f10182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 79) = a (.wire 59 43) * a (.virt 11709) := by
  have c32940 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32941 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32942 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_19
  simp only [← c32940, ← c32941, ← c32942] at e_526_19
  have hr := e_526_19
  linear_combination hr

theorem publicBatchWrapper86_f10183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 3) = a (.wire 59 43) * a (.virt 11711) := by
  have c32943 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32944 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32945 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_0
  simp only [← c32943, ← c32944, ← c32945] at e_527_0
  have hr := e_527_0
  linear_combination hr

theorem publicBatchWrapper86_f10184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 7) = a (.wire 59 43) * a (.virt 11712) := by
  have c32946 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32947 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32948 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_1
  simp only [← c32946, ← c32947, ← c32948] at e_527_1
  have hr := e_527_1
  linear_combination hr

theorem publicBatchWrapper86_f10185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 11) = a (.wire 59 43) * a (.virt 11713) := by
  have c32949 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32950 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32951 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_2
  simp only [← c32949, ← c32950, ← c32951] at e_527_2
  have hr := e_527_2
  linear_combination hr

theorem publicBatchWrapper86_f10186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 15) = a (.wire 59 43) * a (.virt 11714) := by
  have c32952 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32953 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32954 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_3
  simp only [← c32952, ← c32953, ← c32954] at e_527_3
  have hr := e_527_3
  linear_combination hr

theorem publicBatchWrapper86_f10187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 19) = a (.wire 59 43) * a (.virt 11716) := by
  have c32955 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32956 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32957 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_4
  simp only [← c32955, ← c32956, ← c32957] at e_527_4
  have hr := e_527_4
  linear_combination hr

theorem publicBatchWrapper86_f10188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 23) = a (.wire 59 43) * a (.virt 11717) := by
  have c32958 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32959 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32960 := (publicBatchWrapper86_copies1030 a h).1
  have e_527_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_5
  simp only [← c32958, ← c32959, ← c32960] at e_527_5
  have hr := e_527_5
  linear_combination hr

theorem publicBatchWrapper86_f10189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 27) = a (.wire 59 43) * a (.virt 11718) := by
  have c32961 := (publicBatchWrapper86_copies1030 a h).2.1
  have c32962 := (publicBatchWrapper86_copies1030 a h).2.2.1
  have c32963 := (publicBatchWrapper86_copies1030 a h).2.2.2.1
  have e_527_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_6
  simp only [← c32961, ← c32962, ← c32963] at e_527_6
  have hr := e_527_6
  linear_combination hr

theorem publicBatchWrapper86_f10190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 31) = a (.wire 59 43) * a (.virt 11719) := by
  have c32964 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.1
  have c32965 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.1
  have c32966 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.1
  have e_527_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_7
  simp only [← c32964, ← c32965, ← c32966] at e_527_7
  have hr := e_527_7
  linear_combination hr

theorem publicBatchWrapper86_f10191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 35) = a (.wire 59 43) * a (.virt 11721) := by
  have c32967 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.1
  have c32968 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.1
  have c32969 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.1
  have e_527_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_8
  simp only [← c32967, ← c32968, ← c32969] at e_527_8
  have hr := e_527_8
  linear_combination hr

theorem publicBatchWrapper86_f10192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 39) = a (.wire 59 43) * a (.virt 11722) := by
  have c32970 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32971 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32972 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_9
  simp only [← c32970, ← c32971, ← c32972] at e_527_9
  have hr := e_527_9
  linear_combination hr

theorem publicBatchWrapper86_f10193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 43) = a (.wire 59 43) * a (.virt 11723) := by
  have c32973 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32974 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32975 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_10
  simp only [← c32973, ← c32974, ← c32975] at e_527_10
  have hr := e_527_10
  linear_combination hr

theorem publicBatchWrapper86_f10194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 47) = a (.wire 59 43) * a (.virt 11724) := by
  have c32976 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32977 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32978 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_11
  simp only [← c32976, ← c32977, ← c32978] at e_527_11
  have hr := e_527_11
  linear_combination hr

theorem publicBatchWrapper86_f10195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 51) = a (.wire 59 43) * a (.virt 11726) := by
  have c32979 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32980 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32981 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_12
  simp only [← c32979, ← c32980, ← c32981] at e_527_12
  have hr := e_527_12
  linear_combination hr

theorem publicBatchWrapper86_f10196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 55) = a (.wire 59 43) * a (.virt 11727) := by
  have c32982 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32983 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32984 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_13
  simp only [← c32982, ← c32983, ← c32984] at e_527_13
  have hr := e_527_13
  linear_combination hr

theorem publicBatchWrapper86_f10197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 59) = a (.wire 59 43) * a (.virt 11728) := by
  have c32985 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32986 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32987 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_14
  simp only [← c32985, ← c32986, ← c32987] at e_527_14
  have hr := e_527_14
  linear_combination hr

theorem publicBatchWrapper86_f10198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 63) = a (.wire 59 43) * a (.virt 11729) := by
  have c32988 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32989 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32990 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_15
  simp only [← c32988, ← c32989, ← c32990] at e_527_15
  have hr := e_527_15
  linear_combination hr

theorem publicBatchWrapper86_f10199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 67) = a (.wire 59 43) * a (.virt 11731) := by
  have c32991 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32992 := (publicBatchWrapper86_copies1031 a h).1
  have c32993 := (publicBatchWrapper86_copies1031 a h).2.1
  have e_527_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_16
  simp only [← c32991, ← c32992, ← c32993] at e_527_16
  have hr := e_527_16
  linear_combination hr

theorem publicBatchWrapper86_f10200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 71) = a (.wire 59 43) * a (.virt 11732) := by
  have c32994 := (publicBatchWrapper86_copies1031 a h).2.2.1
  have c32995 := (publicBatchWrapper86_copies1031 a h).2.2.2.1
  have c32996 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.1
  have e_527_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_17
  simp only [← c32994, ← c32995, ← c32996] at e_527_17
  have hr := e_527_17
  linear_combination hr

theorem publicBatchWrapper86_f10201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 75) = a (.wire 59 43) * a (.virt 11733) := by
  have c32997 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.1
  have c32998 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.1
  have c32999 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.1
  have e_527_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_18
  simp only [← c32997, ← c32998, ← c32999] at e_527_18
  have hr := e_527_18
  linear_combination hr

theorem publicBatchWrapper86_f10202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 79) = a (.wire 59 43) * a (.virt 11734) := by
  have c33000 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.1
  have c33001 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.1
  have c33002 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_527_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_19
  simp only [← c33000, ← c33001, ← c33002] at e_527_19
  have hr := e_527_19
  linear_combination hr

theorem publicBatchWrapper86_f10203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 3) = a (.wire 59 43) * a (.virt 11736) := by
  have c33003 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33004 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33005 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_0
  simp only [← c33003, ← c33004, ← c33005] at e_528_0
  have hr := e_528_0
  linear_combination hr

theorem publicBatchWrapper86_f10204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 7) = a (.wire 59 43) * a (.virt 11737) := by
  have c33006 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33007 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33008 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_1
  simp only [← c33006, ← c33007, ← c33008] at e_528_1
  have hr := e_528_1
  linear_combination hr

theorem publicBatchWrapper86_f10205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 11) = a (.wire 59 43) * a (.virt 11738) := by
  have c33009 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33010 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33011 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_2
  simp only [← c33009, ← c33010, ← c33011] at e_528_2
  have hr := e_528_2
  linear_combination hr

theorem publicBatchWrapper86_f10206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 15) = a (.wire 59 43) * a (.virt 11739) := by
  have c33012 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33013 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33014 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_3
  simp only [← c33012, ← c33013, ← c33014] at e_528_3
  have hr := e_528_3
  linear_combination hr

theorem publicBatchWrapper86_f10207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 19) = a (.wire 59 43) * a (.virt 11741) := by
  have c33015 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33016 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33017 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_4
  simp only [← c33015, ← c33016, ← c33017] at e_528_4
  have hr := e_528_4
  linear_combination hr

theorem publicBatchWrapper86_f10208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 23) = a (.wire 59 43) * a (.virt 11742) := by
  have c33018 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33019 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33020 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_5
  simp only [← c33018, ← c33019, ← c33020] at e_528_5
  have hr := e_528_5
  linear_combination hr

theorem publicBatchWrapper86_f10209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 27) = a (.wire 59 43) * a (.virt 11743) := by
  have c33021 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33022 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33023 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_528_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_6
  simp only [← c33021, ← c33022, ← c33023] at e_528_6
  have hr := e_528_6
  linear_combination hr

theorem publicBatchWrapper86_f10210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 31) = a (.wire 59 43) * a (.virt 11744) := by
  have c33024 := (publicBatchWrapper86_copies1032 a h).1
  have c33025 := (publicBatchWrapper86_copies1032 a h).2.1
  have c33026 := (publicBatchWrapper86_copies1032 a h).2.2.1
  have e_528_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_7
  simp only [← c33024, ← c33025, ← c33026] at e_528_7
  have hr := e_528_7
  linear_combination hr

theorem publicBatchWrapper86_f10211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 35) = a (.wire 59 43) * a (.virt 11746) := by
  have c33027 := (publicBatchWrapper86_copies1032 a h).2.2.2.1
  have c33028 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.1
  have c33029 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.1
  have e_528_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_8
  simp only [← c33027, ← c33028, ← c33029] at e_528_8
  have hr := e_528_8
  linear_combination hr

theorem publicBatchWrapper86_f10212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 39) = a (.wire 59 43) * a (.virt 11747) := by
  have c33030 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.1
  have c33031 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.1
  have c33032 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.1
  have e_528_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_9
  simp only [← c33030, ← c33031, ← c33032] at e_528_9
  have hr := e_528_9
  linear_combination hr

theorem publicBatchWrapper86_f10213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 43) = a (.wire 59 43) * a (.virt 11748) := by
  have c33033 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.1
  have c33034 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33035 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_10
  simp only [← c33033, ← c33034, ← c33035] at e_528_10
  have hr := e_528_10
  linear_combination hr

theorem publicBatchWrapper86_f10214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 47) = a (.wire 59 43) * a (.virt 11749) := by
  have c33036 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33037 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33038 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_11
  simp only [← c33036, ← c33037, ← c33038] at e_528_11
  have hr := e_528_11
  linear_combination hr

theorem publicBatchWrapper86_f10215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 51) = a (.wire 59 43) * a (.virt 11751) := by
  have c33039 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33040 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33041 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_12
  simp only [← c33039, ← c33040, ← c33041] at e_528_12
  have hr := e_528_12
  linear_combination hr

theorem publicBatchWrapper86_f10216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 55) = a (.wire 59 43) * a (.virt 11752) := by
  have c33042 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33043 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33044 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_13
  simp only [← c33042, ← c33043, ← c33044] at e_528_13
  have hr := e_528_13
  linear_combination hr

theorem publicBatchWrapper86_f10217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 59) = a (.wire 59 43) * a (.virt 11753) := by
  have c33045 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33046 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33047 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_14
  simp only [← c33045, ← c33046, ← c33047] at e_528_14
  have hr := e_528_14
  linear_combination hr

theorem publicBatchWrapper86_f10218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 63) = a (.wire 59 43) * a (.virt 11754) := by
  have c33048 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33049 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33050 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_15
  simp only [← c33048, ← c33049, ← c33050] at e_528_15
  have hr := e_528_15
  linear_combination hr

theorem publicBatchWrapper86_f10219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 67) = a (.wire 59 43) * a (.virt 11756) := by
  have c33051 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33052 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33053 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_16
  simp only [← c33051, ← c33052, ← c33053] at e_528_16
  have hr := e_528_16
  linear_combination hr

theorem publicBatchWrapper86_f10220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 71) = a (.wire 59 43) * a (.virt 11757) := by
  have c33054 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33055 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33056 := (publicBatchWrapper86_copies1033 a h).1
  have e_528_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_17
  simp only [← c33054, ← c33055, ← c33056] at e_528_17
  have hr := e_528_17
  linear_combination hr

theorem publicBatchWrapper86_f10221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 75) = a (.wire 59 43) * a (.virt 11758) := by
  have c33057 := (publicBatchWrapper86_copies1033 a h).2.1
  have c33058 := (publicBatchWrapper86_copies1033 a h).2.2.1
  have c33059 := (publicBatchWrapper86_copies1033 a h).2.2.2.1
  have e_528_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_18
  simp only [← c33057, ← c33058, ← c33059] at e_528_18
  have hr := e_528_18
  linear_combination hr

theorem publicBatchWrapper86_f10222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 79) = a (.wire 59 43) * a (.virt 11759) := by
  have c33060 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.1
  have c33061 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.1
  have c33062 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.1
  have e_528_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_19
  simp only [← c33060, ← c33061, ← c33062] at e_528_19
  have hr := e_528_19
  linear_combination hr

theorem publicBatchWrapper86_f10223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 3) = a (.wire 59 43) * a (.virt 11761) := by
  have c33063 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.1
  have c33064 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.1
  have c33065 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.1
  have e_529_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_0
  simp only [← c33063, ← c33064, ← c33065] at e_529_0
  have hr := e_529_0
  linear_combination hr

theorem publicBatchWrapper86_f10224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 7) = a (.wire 59 43) * a (.virt 11762) := by
  have c33066 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33067 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33068 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_1
  simp only [← c33066, ← c33067, ← c33068] at e_529_1
  have hr := e_529_1
  linear_combination hr

theorem publicBatchWrapper86_f10225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 11) = a (.wire 59 43) * a (.virt 11763) := by
  have c33069 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33070 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33071 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_2
  simp only [← c33069, ← c33070, ← c33071] at e_529_2
  have hr := e_529_2
  linear_combination hr

theorem publicBatchWrapper86_f10226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 15) = a (.wire 59 43) * a (.virt 11764) := by
  have c33072 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33073 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33074 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_3
  simp only [← c33072, ← c33073, ← c33074] at e_529_3
  have hr := e_529_3
  linear_combination hr

theorem publicBatchWrapper86_f10227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 19) = a (.wire 59 43) * a (.virt 11766) := by
  have c33075 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33076 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33077 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_4
  simp only [← c33075, ← c33076, ← c33077] at e_529_4
  have hr := e_529_4
  linear_combination hr

theorem publicBatchWrapper86_f10228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 23) = a (.wire 59 43) * a (.virt 11767) := by
  have c33078 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33079 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33080 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_5
  simp only [← c33078, ← c33079, ← c33080] at e_529_5
  have hr := e_529_5
  linear_combination hr

theorem publicBatchWrapper86_f10229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 27) = a (.wire 59 43) * a (.virt 11768) := by
  have c33081 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33082 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33083 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_6
  simp only [← c33081, ← c33082, ← c33083] at e_529_6
  have hr := e_529_6
  linear_combination hr

theorem publicBatchWrapper86_f10230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 31) = a (.wire 59 43) * a (.virt 11769) := by
  have c33084 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33085 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33086 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_7
  simp only [← c33084, ← c33085, ← c33086] at e_529_7
  have hr := e_529_7
  linear_combination hr

theorem publicBatchWrapper86_f10231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 35) = a (.wire 59 79) * a (.virt 11811) := by
  have c33087 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33088 := (publicBatchWrapper86_copies1034 a h).1
  have c33089 := (publicBatchWrapper86_copies1034 a h).2.1
  have e_529_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_8
  simp only [← c33087, ← c33088, ← c33089] at e_529_8
  have hr := e_529_8
  linear_combination hr

theorem publicBatchWrapper86_f10232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 39) = a (.wire 59 79) * a (.virt 11812) := by
  have c33090 := (publicBatchWrapper86_copies1034 a h).2.2.1
  have c33091 := (publicBatchWrapper86_copies1034 a h).2.2.2.1
  have c33092 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.1
  have e_529_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_9
  simp only [← c33090, ← c33091, ← c33092] at e_529_9
  have hr := e_529_9
  linear_combination hr

theorem publicBatchWrapper86_f10233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 43) = a (.wire 59 79) * a (.virt 11813) := by
  have c33093 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.1
  have c33094 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.1
  have c33095 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.1
  have e_529_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_10
  simp only [← c33093, ← c33094, ← c33095] at e_529_10
  have hr := e_529_10
  linear_combination hr

theorem publicBatchWrapper86_f10234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 47) = a (.wire 59 79) * a (.virt 11814) := by
  have c33096 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.1
  have c33097 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.1
  have c33098 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_529_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_11
  simp only [← c33096, ← c33097, ← c33098] at e_529_11
  have hr := e_529_11
  linear_combination hr

theorem publicBatchWrapper86_f10235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 51) = a (.wire 59 79) * a (.virt 11816) := by
  have c33099 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33100 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33101 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_12
  simp only [← c33099, ← c33100, ← c33101] at e_529_12
  have hr := e_529_12
  linear_combination hr

theorem publicBatchWrapper86_f10236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 55) = a (.wire 59 79) * a (.virt 11817) := by
  have c33102 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33103 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33104 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_13
  simp only [← c33102, ← c33103, ← c33104] at e_529_13
  have hr := e_529_13
  linear_combination hr

theorem publicBatchWrapper86_f10237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 59) = a (.wire 59 79) * a (.virt 11818) := by
  have c33105 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33106 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33107 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_14
  simp only [← c33105, ← c33106, ← c33107] at e_529_14
  have hr := e_529_14
  linear_combination hr

theorem publicBatchWrapper86_f10238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 63) = a (.wire 59 79) * a (.virt 11819) := by
  have c33108 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33109 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33110 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_15
  simp only [← c33108, ← c33109, ← c33110] at e_529_15
  have hr := e_529_15
  linear_combination hr

theorem publicBatchWrapper86_f10239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 67) = a (.wire 59 79) * a (.virt 11821) := by
  have c33111 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33112 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33113 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_16
  simp only [← c33111, ← c33112, ← c33113] at e_529_16
  have hr := e_529_16
  linear_combination hr

theorem publicBatchWrapper86_f10240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 71) = a (.wire 59 79) * a (.virt 11822) := by
  have c33114 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33115 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33116 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_17
  simp only [← c33114, ← c33115, ← c33116] at e_529_17
  have hr := e_529_17
  linear_combination hr

theorem publicBatchWrapper86_f10241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 75) = a (.wire 59 79) * a (.virt 11823) := by
  have c33117 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33118 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33119 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_529_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_18
  simp only [← c33117, ← c33118, ← c33119] at e_529_18
  have hr := e_529_18
  linear_combination hr

theorem publicBatchWrapper86_f10242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 79) = a (.wire 59 79) * a (.virt 11824) := by
  have c33120 := (publicBatchWrapper86_copies1035 a h).1
  have c33121 := (publicBatchWrapper86_copies1035 a h).2.1
  have c33122 := (publicBatchWrapper86_copies1035 a h).2.2.1
  have e_529_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_19
  simp only [← c33120, ← c33121, ← c33122] at e_529_19
  have hr := e_529_19
  linear_combination hr

theorem publicBatchWrapper86_f10243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 3) = a (.wire 59 79) * a (.virt 11826) := by
  have c33123 := (publicBatchWrapper86_copies1035 a h).2.2.2.1
  have c33124 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.1
  have c33125 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.1
  have e_530_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_0
  simp only [← c33123, ← c33124, ← c33125] at e_530_0
  have hr := e_530_0
  linear_combination hr

theorem publicBatchWrapper86_f10244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 7) = a (.wire 59 79) * a (.virt 11827) := by
  have c33126 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.1
  have c33127 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.1
  have c33128 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.1
  have e_530_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_1
  simp only [← c33126, ← c33127, ← c33128] at e_530_1
  have hr := e_530_1
  linear_combination hr

theorem publicBatchWrapper86_f10245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 11) = a (.wire 59 79) * a (.virt 11828) := by
  have c33129 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.1
  have c33130 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33131 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_2
  simp only [← c33129, ← c33130, ← c33131] at e_530_2
  have hr := e_530_2
  linear_combination hr

theorem publicBatchWrapper86_f10246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 15) = a (.wire 59 79) * a (.virt 11829) := by
  have c33132 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33133 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33134 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_3
  simp only [← c33132, ← c33133, ← c33134] at e_530_3
  have hr := e_530_3
  linear_combination hr

theorem publicBatchWrapper86_f10247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 19) = a (.wire 59 79) * a (.virt 11831) := by
  have c33135 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33136 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33137 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_4
  simp only [← c33135, ← c33136, ← c33137] at e_530_4
  have hr := e_530_4
  linear_combination hr

theorem publicBatchWrapper86_f10248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 23) = a (.wire 59 79) * a (.virt 11832) := by
  have c33138 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33139 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33140 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_5
  simp only [← c33138, ← c33139, ← c33140] at e_530_5
  have hr := e_530_5
  linear_combination hr

theorem publicBatchWrapper86_f10249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 27) = a (.wire 59 79) * a (.virt 11833) := by
  have c33141 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33142 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33143 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_6
  simp only [← c33141, ← c33142, ← c33143] at e_530_6
  have hr := e_530_6
  linear_combination hr

theorem publicBatchWrapper86_f10250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 31) = a (.wire 59 79) * a (.virt 11834) := by
  have c33144 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33145 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33146 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_7
  simp only [← c33144, ← c33145, ← c33146] at e_530_7
  have hr := e_530_7
  linear_combination hr

theorem publicBatchWrapper86_f10251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 35) = a (.wire 59 79) * a (.virt 11836) := by
  have c33147 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33148 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33149 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_8
  simp only [← c33147, ← c33148, ← c33149] at e_530_8
  have hr := e_530_8
  linear_combination hr

theorem publicBatchWrapper86_f10252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 39) = a (.wire 59 79) * a (.virt 11837) := by
  have c33150 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33151 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33152 := (publicBatchWrapper86_copies1036 a h).1
  have e_530_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_9
  simp only [← c33150, ← c33151, ← c33152] at e_530_9
  have hr := e_530_9
  linear_combination hr

theorem publicBatchWrapper86_f10253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 43) = a (.wire 59 79) * a (.virt 11838) := by
  have c33153 := (publicBatchWrapper86_copies1036 a h).2.1
  have c33154 := (publicBatchWrapper86_copies1036 a h).2.2.1
  have c33155 := (publicBatchWrapper86_copies1036 a h).2.2.2.1
  have e_530_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_10
  simp only [← c33153, ← c33154, ← c33155] at e_530_10
  have hr := e_530_10
  linear_combination hr

theorem publicBatchWrapper86_f10254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 47) = a (.wire 59 79) * a (.virt 11839) := by
  have c33156 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.1
  have c33157 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.1
  have c33158 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.1
  have e_530_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_11
  simp only [← c33156, ← c33157, ← c33158] at e_530_11
  have hr := e_530_11
  linear_combination hr

theorem publicBatchWrapper86_f10255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 51) = a (.wire 59 79) * a (.virt 11841) := by
  have c33159 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.1
  have c33160 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.1
  have c33161 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.1
  have e_530_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_12
  simp only [← c33159, ← c33160, ← c33161] at e_530_12
  have hr := e_530_12
  linear_combination hr

theorem publicBatchWrapper86_f10256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 55) = a (.wire 59 79) * a (.virt 11842) := by
  have c33162 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33163 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33164 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_13
  simp only [← c33162, ← c33163, ← c33164] at e_530_13
  have hr := e_530_13
  linear_combination hr

theorem publicBatchWrapper86_f10257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 59) = a (.wire 59 79) * a (.virt 11843) := by
  have c33165 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33166 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33167 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_14
  simp only [← c33165, ← c33166, ← c33167] at e_530_14
  have hr := e_530_14
  linear_combination hr

theorem publicBatchWrapper86_f10258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 63) = a (.wire 59 79) * a (.virt 11844) := by
  have c33168 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33169 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33170 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_15
  simp only [← c33168, ← c33169, ← c33170] at e_530_15
  have hr := e_530_15
  linear_combination hr

theorem publicBatchWrapper86_f10259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 67) = a (.wire 59 79) * a (.virt 11846) := by
  have c33171 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33172 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33173 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_16
  simp only [← c33171, ← c33172, ← c33173] at e_530_16
  have hr := e_530_16
  linear_combination hr

theorem publicBatchWrapper86_f10260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 71) = a (.wire 59 79) * a (.virt 11847) := by
  have c33174 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33175 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33176 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_17
  simp only [← c33174, ← c33175, ← c33176] at e_530_17
  have hr := e_530_17
  linear_combination hr

theorem publicBatchWrapper86_f10261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 75) = a (.wire 59 79) * a (.virt 11848) := by
  have c33177 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33178 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33179 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_18
  simp only [← c33177, ← c33178, ← c33179] at e_530_18
  have hr := e_530_18
  linear_combination hr

theorem publicBatchWrapper86_f10262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 79) = a (.wire 59 79) * a (.virt 11849) := by
  have c33180 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33181 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33182 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_19
  simp only [← c33180, ← c33181, ← c33182] at e_530_19
  have hr := e_530_19
  linear_combination hr

theorem publicBatchWrapper86_f10263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 3) = a (.wire 59 79) * a (.virt 11851) := by
  have c33183 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33184 := (publicBatchWrapper86_copies1037 a h).1
  have c33185 := (publicBatchWrapper86_copies1037 a h).2.1
  have e_531_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_0
  simp only [← c33183, ← c33184, ← c33185] at e_531_0
  have hr := e_531_0
  linear_combination hr

theorem publicBatchWrapper86_f10264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 7) = a (.wire 59 79) * a (.virt 11852) := by
  have c33186 := (publicBatchWrapper86_copies1037 a h).2.2.1
  have c33187 := (publicBatchWrapper86_copies1037 a h).2.2.2.1
  have c33188 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.1
  have e_531_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_1
  simp only [← c33186, ← c33187, ← c33188] at e_531_1
  have hr := e_531_1
  linear_combination hr

theorem publicBatchWrapper86_f10265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 11) = a (.wire 59 79) * a (.virt 11853) := by
  have c33189 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.1
  have c33190 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.1
  have c33191 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.1
  have e_531_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_2
  simp only [← c33189, ← c33190, ← c33191] at e_531_2
  have hr := e_531_2
  linear_combination hr

theorem publicBatchWrapper86_f10266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 15) = a (.wire 59 79) * a (.virt 11854) := by
  have c33192 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.1
  have c33193 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.1
  have c33194 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_531_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_3
  simp only [← c33192, ← c33193, ← c33194] at e_531_3
  have hr := e_531_3
  linear_combination hr

theorem publicBatchWrapper86_f10267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 19) = a (.wire 59 79) * a (.virt 11856) := by
  have c33195 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33196 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33197 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_4
  simp only [← c33195, ← c33196, ← c33197] at e_531_4
  have hr := e_531_4
  linear_combination hr

theorem publicBatchWrapper86_f10268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 23) = a (.wire 59 79) * a (.virt 11857) := by
  have c33198 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33199 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33200 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_5
  simp only [← c33198, ← c33199, ← c33200] at e_531_5
  have hr := e_531_5
  linear_combination hr

theorem publicBatchWrapper86_f10269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 27) = a (.wire 59 79) * a (.virt 11858) := by
  have c33201 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33202 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33203 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_6
  simp only [← c33201, ← c33202, ← c33203] at e_531_6
  have hr := e_531_6
  linear_combination hr

theorem publicBatchWrapper86_f10270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 31) = a (.wire 59 79) * a (.virt 11859) := by
  have c33204 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33205 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33206 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_7
  simp only [← c33204, ← c33205, ← c33206] at e_531_7
  have hr := e_531_7
  linear_combination hr

theorem publicBatchWrapper86_f10271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 35) = a (.wire 59 79) * a (.virt 11861) := by
  have c33207 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33208 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33209 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_8
  simp only [← c33207, ← c33208, ← c33209] at e_531_8
  have hr := e_531_8
  linear_combination hr

theorem publicBatchWrapper86_f10272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 39) = a (.wire 59 79) * a (.virt 11862) := by
  have c33210 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33211 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33212 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_9
  simp only [← c33210, ← c33211, ← c33212] at e_531_9
  have hr := e_531_9
  linear_combination hr

theorem publicBatchWrapper86_f10273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 43) = a (.wire 59 79) * a (.virt 11863) := by
  have c33213 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33214 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33215 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_531_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_10
  simp only [← c33213, ← c33214, ← c33215] at e_531_10
  have hr := e_531_10
  linear_combination hr

theorem publicBatchWrapper86_f10274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 47) = a (.wire 59 79) * a (.virt 11864) := by
  have c33216 := (publicBatchWrapper86_copies1038 a h).1
  have c33217 := (publicBatchWrapper86_copies1038 a h).2.1
  have c33218 := (publicBatchWrapper86_copies1038 a h).2.2.1
  have e_531_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_11
  simp only [← c33216, ← c33217, ← c33218] at e_531_11
  have hr := e_531_11
  linear_combination hr

theorem publicBatchWrapper86_f10275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 51) = a (.wire 59 79) * a (.virt 11866) := by
  have c33219 := (publicBatchWrapper86_copies1038 a h).2.2.2.1
  have c33220 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.1
  have c33221 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.1
  have e_531_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_12
  simp only [← c33219, ← c33220, ← c33221] at e_531_12
  have hr := e_531_12
  linear_combination hr

theorem publicBatchWrapper86_f10276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 55) = a (.wire 59 79) * a (.virt 11867) := by
  have c33222 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.1
  have c33223 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.1
  have c33224 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.1
  have e_531_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_13
  simp only [← c33222, ← c33223, ← c33224] at e_531_13
  have hr := e_531_13
  linear_combination hr

theorem publicBatchWrapper86_f10277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 59) = a (.wire 59 79) * a (.virt 11868) := by
  have c33225 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.1
  have c33226 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33227 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_14
  simp only [← c33225, ← c33226, ← c33227] at e_531_14
  have hr := e_531_14
  linear_combination hr

theorem publicBatchWrapper86_f10278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 63) = a (.wire 59 79) * a (.virt 11869) := by
  have c33228 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33229 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33230 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_15
  simp only [← c33228, ← c33229, ← c33230] at e_531_15
  have hr := e_531_15
  linear_combination hr

theorem publicBatchWrapper86_f10279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 67) = a (.wire 59 79) * a (.virt 11871) := by
  have c33231 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33232 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33233 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_16
  simp only [← c33231, ← c33232, ← c33233] at e_531_16
  have hr := e_531_16
  linear_combination hr

theorem publicBatchWrapper86_f10280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 71) = a (.wire 59 79) * a (.virt 11872) := by
  have c33234 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33235 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33236 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_17
  simp only [← c33234, ← c33235, ← c33236] at e_531_17
  have hr := e_531_17
  linear_combination hr

theorem publicBatchWrapper86_f10281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 75) = a (.wire 59 79) * a (.virt 11873) := by
  have c33237 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33238 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33239 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_18
  simp only [← c33237, ← c33238, ← c33239] at e_531_18
  have hr := e_531_18
  linear_combination hr

theorem publicBatchWrapper86_f10282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 79) = a (.wire 59 79) * a (.virt 11874) := by
  have c33240 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33241 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33242 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_19
  simp only [← c33240, ← c33241, ← c33242] at e_531_19
  have hr := e_531_19
  linear_combination hr

theorem publicBatchWrapper86_f10283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 3) = a (.wire 59 79) * a (.virt 11876) := by
  have c33243 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33244 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33245 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_0
  simp only [← c33243, ← c33244, ← c33245] at e_532_0
  have hr := e_532_0
  linear_combination hr

theorem publicBatchWrapper86_f10284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 7) = a (.wire 59 79) * a (.virt 11877) := by
  have c33246 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33247 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33248 := (publicBatchWrapper86_copies1039 a h).1
  have e_532_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_1
  simp only [← c33246, ← c33247, ← c33248] at e_532_1
  have hr := e_532_1
  linear_combination hr

theorem publicBatchWrapper86_f10285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 11) = a (.wire 59 79) * a (.virt 11878) := by
  have c33249 := (publicBatchWrapper86_copies1039 a h).2.1
  have c33250 := (publicBatchWrapper86_copies1039 a h).2.2.1
  have c33251 := (publicBatchWrapper86_copies1039 a h).2.2.2.1
  have e_532_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_2
  simp only [← c33249, ← c33250, ← c33251] at e_532_2
  have hr := e_532_2
  linear_combination hr

theorem publicBatchWrapper86_f10286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 15) = a (.wire 59 79) * a (.virt 11879) := by
  have c33252 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.1
  have c33253 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.1
  have c33254 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.1
  have e_532_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_3
  simp only [← c33252, ← c33253, ← c33254] at e_532_3
  have hr := e_532_3
  linear_combination hr

theorem publicBatchWrapper86_f10287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 19) = a (.wire 59 79) * a (.virt 11881) := by
  have c33255 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.1
  have c33256 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.1
  have c33257 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.1
  have e_532_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_4
  simp only [← c33255, ← c33256, ← c33257] at e_532_4
  have hr := e_532_4
  linear_combination hr

theorem publicBatchWrapper86_f10288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 23) = a (.wire 59 79) * a (.virt 11882) := by
  have c33258 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33259 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33260 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_5
  simp only [← c33258, ← c33259, ← c33260] at e_532_5
  have hr := e_532_5
  linear_combination hr

theorem publicBatchWrapper86_f10289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 27) = a (.wire 59 79) * a (.virt 11883) := by
  have c33261 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33262 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33263 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_6
  simp only [← c33261, ← c33262, ← c33263] at e_532_6
  have hr := e_532_6
  linear_combination hr

theorem publicBatchWrapper86_f10290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 31) = a (.wire 59 79) * a (.virt 11884) := by
  have c33264 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33265 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33266 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_7
  simp only [← c33264, ← c33265, ← c33266] at e_532_7
  have hr := e_532_7
  linear_combination hr

theorem publicBatchWrapper86_f10291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 35) = a (.wire 59 79) * a (.virt 11886) := by
  have c33267 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33268 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33269 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_8
  simp only [← c33267, ← c33268, ← c33269] at e_532_8
  have hr := e_532_8
  linear_combination hr

theorem publicBatchWrapper86_f10292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 39) = a (.wire 59 79) * a (.virt 11887) := by
  have c33270 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33271 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33272 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_9
  simp only [← c33270, ← c33271, ← c33272] at e_532_9
  have hr := e_532_9
  linear_combination hr

theorem publicBatchWrapper86_f10293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 43) = a (.wire 59 79) * a (.virt 11888) := by
  have c33273 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33274 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33275 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_10
  simp only [← c33273, ← c33274, ← c33275] at e_532_10
  have hr := e_532_10
  linear_combination hr

theorem publicBatchWrapper86_f10294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 47) = a (.wire 59 79) * a (.virt 11889) := by
  have c33276 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33277 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33278 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_11
  simp only [← c33276, ← c33277, ← c33278] at e_532_11
  have hr := e_532_11
  linear_combination hr

theorem publicBatchWrapper86_f10295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 51) = a (.wire 59 79) * a (.virt 11891) := by
  have c33279 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33280 := (publicBatchWrapper86_copies1040 a h).1
  have c33281 := (publicBatchWrapper86_copies1040 a h).2.1
  have e_532_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_12
  simp only [← c33279, ← c33280, ← c33281] at e_532_12
  have hr := e_532_12
  linear_combination hr

theorem publicBatchWrapper86_f10296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 55) = a (.wire 59 79) * a (.virt 11892) := by
  have c33282 := (publicBatchWrapper86_copies1040 a h).2.2.1
  have c33283 := (publicBatchWrapper86_copies1040 a h).2.2.2.1
  have c33284 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.1
  have e_532_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_13
  simp only [← c33282, ← c33283, ← c33284] at e_532_13
  have hr := e_532_13
  linear_combination hr

theorem publicBatchWrapper86_f10297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 59) = a (.wire 59 79) * a (.virt 11893) := by
  have c33285 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.1
  have c33286 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.1
  have c33287 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.1
  have e_532_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_14
  simp only [← c33285, ← c33286, ← c33287] at e_532_14
  have hr := e_532_14
  linear_combination hr

theorem publicBatchWrapper86_f10298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 63) = a (.wire 59 79) * a (.virt 11894) := by
  have c33288 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.1
  have c33289 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.1
  have c33290 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_532_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_15
  simp only [← c33288, ← c33289, ← c33290] at e_532_15
  have hr := e_532_15
  linear_combination hr

theorem publicBatchWrapper86_f10299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 67) = a (.wire 59 79) * a (.virt 11896) := by
  have c33291 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33292 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33293 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_16
  simp only [← c33291, ← c33292, ← c33293] at e_532_16
  have hr := e_532_16
  linear_combination hr

theorem publicBatchWrapper86_f10300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 71) = a (.wire 59 79) * a (.virt 11897) := by
  have c33294 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33295 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33296 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_17
  simp only [← c33294, ← c33295, ← c33296] at e_532_17
  have hr := e_532_17
  linear_combination hr

theorem publicBatchWrapper86_f10301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 75) = a (.wire 59 79) * a (.virt 11898) := by
  have c33297 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33298 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33299 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_18
  simp only [← c33297, ← c33298, ← c33299] at e_532_18
  have hr := e_532_18
  linear_combination hr

theorem publicBatchWrapper86_f10302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 79) = a (.wire 59 79) * a (.virt 11899) := by
  have c33300 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33301 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33302 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_19
  simp only [← c33300, ← c33301, ← c33302] at e_532_19
  have hr := e_532_19
  linear_combination hr

theorem publicBatchWrapper86_f10303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 3) = a (.wire 59 79) * a (.virt 11901) := by
  have c33303 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33304 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33305 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_0
  simp only [← c33303, ← c33304, ← c33305] at e_533_0
  have hr := e_533_0
  linear_combination hr

theorem publicBatchWrapper86_f10304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 7) = a (.wire 59 79) * a (.virt 11902) := by
  have c33306 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33307 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33308 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_1
  simp only [← c33306, ← c33307, ← c33308] at e_533_1
  have hr := e_533_1
  linear_combination hr

theorem publicBatchWrapper86_f10305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 11) = a (.wire 59 79) * a (.virt 11903) := by
  have c33309 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33310 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33311 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_533_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_2
  simp only [← c33309, ← c33310, ← c33311] at e_533_2
  have hr := e_533_2
  linear_combination hr

theorem publicBatchWrapper86_f10306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 15) = a (.wire 59 79) * a (.virt 11904) := by
  have c33312 := (publicBatchWrapper86_copies1041 a h).1
  have c33313 := (publicBatchWrapper86_copies1041 a h).2.1
  have c33314 := (publicBatchWrapper86_copies1041 a h).2.2.1
  have e_533_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_3
  simp only [← c33312, ← c33313, ← c33314] at e_533_3
  have hr := e_533_3
  linear_combination hr

theorem publicBatchWrapper86_f10307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 19) = a (.wire 59 79) * a (.virt 11906) := by
  have c33315 := (publicBatchWrapper86_copies1041 a h).2.2.2.1
  have c33316 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.1
  have c33317 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.1
  have e_533_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_4
  simp only [← c33315, ← c33316, ← c33317] at e_533_4
  have hr := e_533_4
  linear_combination hr

theorem publicBatchWrapper86_f10308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 23) = a (.wire 59 79) * a (.virt 11907) := by
  have c33318 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.1
  have c33319 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.1
  have c33320 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.1
  have e_533_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_5
  simp only [← c33318, ← c33319, ← c33320] at e_533_5
  have hr := e_533_5
  linear_combination hr

theorem publicBatchWrapper86_f10309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 27) = a (.wire 59 79) * a (.virt 11908) := by
  have c33321 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.1
  have c33322 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33323 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_6
  simp only [← c33321, ← c33322, ← c33323] at e_533_6
  have hr := e_533_6
  linear_combination hr

theorem publicBatchWrapper86_f10310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 31) = a (.wire 59 79) * a (.virt 11909) := by
  have c33324 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33325 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33326 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_7
  simp only [← c33324, ← c33325, ← c33326] at e_533_7
  have hr := e_533_7
  linear_combination hr

theorem publicBatchWrapper86_f10311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 35) = a (.wire 59 79) * a (.virt 11911) := by
  have c33327 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33328 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33329 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_8
  simp only [← c33327, ← c33328, ← c33329] at e_533_8
  have hr := e_533_8
  linear_combination hr

theorem publicBatchWrapper86_f10312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 39) = a (.wire 59 79) * a (.virt 11912) := by
  have c33330 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33331 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33332 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_9
  simp only [← c33330, ← c33331, ← c33332] at e_533_9
  have hr := e_533_9
  linear_combination hr

theorem publicBatchWrapper86_f10313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 43) = a (.wire 59 79) * a (.virt 11913) := by
  have c33333 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33334 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33335 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_10
  simp only [← c33333, ← c33334, ← c33335] at e_533_10
  have hr := e_533_10
  linear_combination hr

theorem publicBatchWrapper86_f10314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 47) = a (.wire 59 79) * a (.virt 11914) := by
  have c33336 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33337 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33338 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_11
  simp only [← c33336, ← c33337, ← c33338] at e_533_11
  have hr := e_533_11
  linear_combination hr

theorem publicBatchWrapper86_f10315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 51) = a (.wire 59 79) * a (.virt 11916) := by
  have c33339 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33340 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33341 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_12
  simp only [← c33339, ← c33340, ← c33341] at e_533_12
  have hr := e_533_12
  linear_combination hr

theorem publicBatchWrapper86_f10316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 55) = a (.wire 59 79) * a (.virt 11917) := by
  have c33342 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33343 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33344 := (publicBatchWrapper86_copies1042 a h).1
  have e_533_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_13
  simp only [← c33342, ← c33343, ← c33344] at e_533_13
  have hr := e_533_13
  linear_combination hr

theorem publicBatchWrapper86_f10317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 59) = a (.wire 59 79) * a (.virt 11918) := by
  have c33345 := (publicBatchWrapper86_copies1042 a h).2.1
  have c33346 := (publicBatchWrapper86_copies1042 a h).2.2.1
  have c33347 := (publicBatchWrapper86_copies1042 a h).2.2.2.1
  have e_533_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_14
  simp only [← c33345, ← c33346, ← c33347] at e_533_14
  have hr := e_533_14
  linear_combination hr

theorem publicBatchWrapper86_f10318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 63) = a (.wire 59 79) * a (.virt 11919) := by
  have c33348 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.1
  have c33349 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.1
  have c33350 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.1
  have e_533_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_15
  simp only [← c33348, ← c33349, ← c33350] at e_533_15
  have hr := e_533_15
  linear_combination hr

theorem publicBatchWrapper86_f10319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 67) = a (.wire 59 79) * a (.virt 11921) := by
  have c33351 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.1
  have c33352 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.1
  have c33353 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.1
  have e_533_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_16
  simp only [← c33351, ← c33352, ← c33353] at e_533_16
  have hr := e_533_16
  linear_combination hr

theorem publicBatchWrapper86_f10320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 71) = a (.wire 59 79) * a (.virt 11922) := by
  have c33354 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33355 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33356 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_17
  simp only [← c33354, ← c33355, ← c33356] at e_533_17
  have hr := e_533_17
  linear_combination hr

theorem publicBatchWrapper86_f10321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 75) = a (.wire 59 79) * a (.virt 11923) := by
  have c33357 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33358 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33359 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_18
  simp only [← c33357, ← c33358, ← c33359] at e_533_18
  have hr := e_533_18
  linear_combination hr

theorem publicBatchWrapper86_f10322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 79) = a (.wire 59 79) * a (.virt 11924) := by
  have c33360 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33361 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33362 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_19
  simp only [← c33360, ← c33361, ← c33362] at e_533_19
  have hr := e_533_19
  linear_combination hr

theorem publicBatchWrapper86_f10323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 3) = a (.wire 59 79) * a (.virt 11926) := by
  have c33363 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33364 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33365 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_0
  simp only [← c33363, ← c33364, ← c33365] at e_534_0
  have hr := e_534_0
  linear_combination hr

theorem publicBatchWrapper86_f10324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 7) = a (.wire 59 79) * a (.virt 11927) := by
  have c33366 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33367 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33368 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_1
  simp only [← c33366, ← c33367, ← c33368] at e_534_1
  have hr := e_534_1
  linear_combination hr

theorem publicBatchWrapper86_f10325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 11) = a (.wire 59 79) * a (.virt 11928) := by
  have c33369 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33370 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33371 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_2
  simp only [← c33369, ← c33370, ← c33371] at e_534_2
  have hr := e_534_2
  linear_combination hr

theorem publicBatchWrapper86_f10326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 15) = a (.wire 59 79) * a (.virt 11929) := by
  have c33372 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33373 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33374 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_3
  simp only [← c33372, ← c33373, ← c33374] at e_534_3
  have hr := e_534_3
  linear_combination hr

theorem publicBatchWrapper86_f10327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 19) = a (.wire 59 79) * a (.virt 11931) := by
  have c33375 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33376 := (publicBatchWrapper86_copies1043 a h).1
  have c33377 := (publicBatchWrapper86_copies1043 a h).2.1
  have e_534_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_4
  simp only [← c33375, ← c33376, ← c33377] at e_534_4
  have hr := e_534_4
  linear_combination hr

theorem publicBatchWrapper86_f10328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 23) = a (.wire 59 79) * a (.virt 11932) := by
  have c33378 := (publicBatchWrapper86_copies1043 a h).2.2.1
  have c33379 := (publicBatchWrapper86_copies1043 a h).2.2.2.1
  have c33380 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.1
  have e_534_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_5
  simp only [← c33378, ← c33379, ← c33380] at e_534_5
  have hr := e_534_5
  linear_combination hr

theorem publicBatchWrapper86_f10329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 27) = a (.wire 59 79) * a (.virt 11933) := by
  have c33381 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.1
  have c33382 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.1
  have c33383 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.1
  have e_534_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_6
  simp only [← c33381, ← c33382, ← c33383] at e_534_6
  have hr := e_534_6
  linear_combination hr

theorem publicBatchWrapper86_f10330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 31) = a (.wire 59 79) * a (.virt 11934) := by
  have c33384 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.1
  have c33385 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.1
  have c33386 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_534_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_7
  simp only [← c33384, ← c33385, ← c33386] at e_534_7
  have hr := e_534_7
  linear_combination hr

theorem publicBatchWrapper86_f10331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 35) = a (.wire 59 79) * a (.virt 11936) := by
  have c33387 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33388 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33389 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_8
  simp only [← c33387, ← c33388, ← c33389] at e_534_8
  have hr := e_534_8
  linear_combination hr

theorem publicBatchWrapper86_f10332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 39) = a (.wire 59 79) * a (.virt 11937) := by
  have c33390 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33391 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33392 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_9
  simp only [← c33390, ← c33391, ← c33392] at e_534_9
  have hr := e_534_9
  linear_combination hr

theorem publicBatchWrapper86_f10333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 43) = a (.wire 59 79) * a (.virt 11938) := by
  have c33393 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33394 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33395 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_10
  simp only [← c33393, ← c33394, ← c33395] at e_534_10
  have hr := e_534_10
  linear_combination hr

theorem publicBatchWrapper86_f10334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 47) = a (.wire 59 79) * a (.virt 11939) := by
  have c33396 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33397 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33398 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_11
  simp only [← c33396, ← c33397, ← c33398] at e_534_11
  have hr := e_534_11
  linear_combination hr

theorem publicBatchWrapper86_f10335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 51) = a (.wire 59 79) * a (.virt 11941) := by
  have c33399 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33400 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33401 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_12
  simp only [← c33399, ← c33400, ← c33401] at e_534_12
  have hr := e_534_12
  linear_combination hr

theorem publicBatchWrapper86_f10336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 55) = a (.wire 59 79) * a (.virt 11942) := by
  have c33402 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33403 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33404 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_13
  simp only [← c33402, ← c33403, ← c33404] at e_534_13
  have hr := e_534_13
  linear_combination hr

theorem publicBatchWrapper86_f10337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 59) = a (.wire 59 79) * a (.virt 11943) := by
  have c33405 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33406 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33407 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_534_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_14
  simp only [← c33405, ← c33406, ← c33407] at e_534_14
  have hr := e_534_14
  linear_combination hr

theorem publicBatchWrapper86_f10338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 63) = a (.wire 59 79) * a (.virt 11944) := by
  have c33408 := (publicBatchWrapper86_copies1044 a h).1
  have c33409 := (publicBatchWrapper86_copies1044 a h).2.1
  have c33410 := (publicBatchWrapper86_copies1044 a h).2.2.1
  have e_534_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_15
  simp only [← c33408, ← c33409, ← c33410] at e_534_15
  have hr := e_534_15
  linear_combination hr

theorem publicBatchWrapper86_f10339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 67) = a (.wire 59 79) * a (.virt 11946) := by
  have c33411 := (publicBatchWrapper86_copies1044 a h).2.2.2.1
  have c33412 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.1
  have c33413 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.1
  have e_534_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_16
  simp only [← c33411, ← c33412, ← c33413] at e_534_16
  have hr := e_534_16
  linear_combination hr

theorem publicBatchWrapper86_f10340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 71) = a (.wire 59 79) * a (.virt 11947) := by
  have c33414 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.1
  have c33415 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.1
  have c33416 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.1
  have e_534_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_17
  simp only [← c33414, ← c33415, ← c33416] at e_534_17
  have hr := e_534_17
  linear_combination hr

theorem publicBatchWrapper86_f10341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 75) = a (.wire 59 79) * a (.virt 11948) := by
  have c33417 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.1
  have c33418 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33419 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_18
  simp only [← c33417, ← c33418, ← c33419] at e_534_18
  have hr := e_534_18
  linear_combination hr

theorem publicBatchWrapper86_f10342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 79) = a (.wire 59 79) * a (.virt 11949) := by
  have c33420 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33421 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33422 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_19
  simp only [← c33420, ← c33421, ← c33422] at e_534_19
  have hr := e_534_19
  linear_combination hr

theorem publicBatchWrapper86_f10343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 3) = a (.wire 59 79) * a (.virt 11951) := by
  have c33423 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33424 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33425 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_0
  simp only [← c33423, ← c33424, ← c33425] at e_535_0
  have hr := e_535_0
  linear_combination hr

theorem publicBatchWrapper86_f10344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 7) = a (.wire 59 79) * a (.virt 11952) := by
  have c33426 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33427 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33428 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_1
  simp only [← c33426, ← c33427, ← c33428] at e_535_1
  have hr := e_535_1
  linear_combination hr

theorem publicBatchWrapper86_f10345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 11) = a (.wire 59 79) * a (.virt 11953) := by
  have c33429 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33430 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33431 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_2
  simp only [← c33429, ← c33430, ← c33431] at e_535_2
  have hr := e_535_2
  linear_combination hr

theorem publicBatchWrapper86_f10346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 15) = a (.wire 59 79) * a (.virt 11954) := by
  have c33432 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33433 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33434 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_3
  simp only [← c33432, ← c33433, ← c33434] at e_535_3
  have hr := e_535_3
  linear_combination hr

theorem publicBatchWrapper86_f10347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 19) = a (.wire 59 79) * a (.virt 11956) := by
  have c33435 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33436 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33437 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_4
  simp only [← c33435, ← c33436, ← c33437] at e_535_4
  have hr := e_535_4
  linear_combination hr

theorem publicBatchWrapper86_f10348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 23) = a (.wire 59 79) * a (.virt 11957) := by
  have c33438 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33439 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33440 := (publicBatchWrapper86_copies1045 a h).1
  have e_535_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_5
  simp only [← c33438, ← c33439, ← c33440] at e_535_5
  have hr := e_535_5
  linear_combination hr

theorem publicBatchWrapper86_f10349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 27) = a (.wire 59 79) * a (.virt 11958) := by
  have c33441 := (publicBatchWrapper86_copies1045 a h).2.1
  have c33442 := (publicBatchWrapper86_copies1045 a h).2.2.1
  have c33443 := (publicBatchWrapper86_copies1045 a h).2.2.2.1
  have e_535_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_6
  simp only [← c33441, ← c33442, ← c33443] at e_535_6
  have hr := e_535_6
  linear_combination hr

theorem publicBatchWrapper86_f10350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 31) = a (.wire 59 79) * a (.virt 11959) := by
  have c33444 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.1
  have c33445 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.1
  have c33446 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.1
  have e_535_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_7
  simp only [← c33444, ← c33445, ← c33446] at e_535_7
  have hr := e_535_7
  linear_combination hr

theorem publicBatchWrapper86_f10351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 35) = a (.wire 59 79) * a (.virt 11961) := by
  have c33447 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.1
  have c33448 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.1
  have c33449 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.1
  have e_535_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_8
  simp only [← c33447, ← c33448, ← c33449] at e_535_8
  have hr := e_535_8
  linear_combination hr

theorem publicBatchWrapper86_f10352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 39) = a (.wire 59 79) * a (.virt 11962) := by
  have c33450 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33451 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33452 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_9
  simp only [← c33450, ← c33451, ← c33452] at e_535_9
  have hr := e_535_9
  linear_combination hr

theorem publicBatchWrapper86_f10353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 43) = a (.wire 59 79) * a (.virt 11963) := by
  have c33453 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33454 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33455 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_10
  simp only [← c33453, ← c33454, ← c33455] at e_535_10
  have hr := e_535_10
  linear_combination hr

theorem publicBatchWrapper86_f10354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 47) = a (.wire 59 79) * a (.virt 11964) := by
  have c33456 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33457 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33458 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_11
  simp only [← c33456, ← c33457, ← c33458] at e_535_11
  have hr := e_535_11
  linear_combination hr

theorem publicBatchWrapper86_f10355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 51) = a (.wire 59 79) * a (.virt 11966) := by
  have c33459 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33460 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33461 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_12
  simp only [← c33459, ← c33460, ← c33461] at e_535_12
  have hr := e_535_12
  linear_combination hr

theorem publicBatchWrapper86_f10356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 55) = a (.wire 59 79) * a (.virt 11967) := by
  have c33462 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33463 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33464 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_13
  simp only [← c33462, ← c33463, ← c33464] at e_535_13
  have hr := e_535_13
  linear_combination hr

theorem publicBatchWrapper86_f10357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 59) = a (.wire 59 79) * a (.virt 11968) := by
  have c33465 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33466 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33467 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_14
  simp only [← c33465, ← c33466, ← c33467] at e_535_14
  have hr := e_535_14
  linear_combination hr

theorem publicBatchWrapper86_f10358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 63) = a (.wire 59 79) * a (.virt 11969) := by
  have c33468 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33469 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33470 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_15
  simp only [← c33468, ← c33469, ← c33470] at e_535_15
  have hr := e_535_15
  linear_combination hr

theorem publicBatchWrapper86_f10359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 67) = a (.wire 61 35) * a (.virt 12011) := by
  have c33471 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33472 := (publicBatchWrapper86_copies1046 a h).1
  have c33473 := (publicBatchWrapper86_copies1046 a h).2.1
  have e_535_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_16
  simp only [← c33471, ← c33472, ← c33473] at e_535_16
  have hr := e_535_16
  linear_combination hr

theorem publicBatchWrapper86_f10360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 71) = a (.wire 61 35) * a (.virt 12012) := by
  have c33474 := (publicBatchWrapper86_copies1046 a h).2.2.1
  have c33475 := (publicBatchWrapper86_copies1046 a h).2.2.2.1
  have c33476 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.1
  have e_535_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_17
  simp only [← c33474, ← c33475, ← c33476] at e_535_17
  have hr := e_535_17
  linear_combination hr

theorem publicBatchWrapper86_f10361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 75) = a (.wire 61 35) * a (.virt 12013) := by
  have c33477 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.1
  have c33478 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.1
  have c33479 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.1
  have e_535_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_18
  simp only [← c33477, ← c33478, ← c33479] at e_535_18
  have hr := e_535_18
  linear_combination hr

theorem publicBatchWrapper86_f10362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 79) = a (.wire 61 35) * a (.virt 12014) := by
  have c33480 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.1
  have c33481 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.1
  have c33482 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_535_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_19
  simp only [← c33480, ← c33481, ← c33482] at e_535_19
  have hr := e_535_19
  linear_combination hr

theorem publicBatchWrapper86_f10363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 3) = a (.wire 61 35) * a (.virt 12016) := by
  have c33483 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33484 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33485 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_0
  simp only [← c33483, ← c33484, ← c33485] at e_536_0
  have hr := e_536_0
  linear_combination hr

theorem publicBatchWrapper86_f10364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 7) = a (.wire 61 35) * a (.virt 12017) := by
  have c33486 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33487 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33488 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_1
  simp only [← c33486, ← c33487, ← c33488] at e_536_1
  have hr := e_536_1
  linear_combination hr

theorem publicBatchWrapper86_f10365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 11) = a (.wire 61 35) * a (.virt 12018) := by
  have c33489 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33490 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33491 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_2
  simp only [← c33489, ← c33490, ← c33491] at e_536_2
  have hr := e_536_2
  linear_combination hr

theorem publicBatchWrapper86_f10366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 15) = a (.wire 61 35) * a (.virt 12019) := by
  have c33492 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33493 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33494 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_3
  simp only [← c33492, ← c33493, ← c33494] at e_536_3
  have hr := e_536_3
  linear_combination hr

theorem publicBatchWrapper86_f10367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 19) = a (.wire 61 35) * a (.virt 12021) := by
  have c33495 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33496 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33497 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_4
  simp only [← c33495, ← c33496, ← c33497] at e_536_4
  have hr := e_536_4
  linear_combination hr

theorem publicBatchWrapper86_f10368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 23) = a (.wire 61 35) * a (.virt 12022) := by
  have c33498 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33499 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33500 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_5
  simp only [← c33498, ← c33499, ← c33500] at e_536_5
  have hr := e_536_5
  linear_combination hr

theorem publicBatchWrapper86_f10369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 27) = a (.wire 61 35) * a (.virt 12023) := by
  have c33501 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33502 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33503 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_536_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_6
  simp only [← c33501, ← c33502, ← c33503] at e_536_6
  have hr := e_536_6
  linear_combination hr

theorem publicBatchWrapper86_f10370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 31) = a (.wire 61 35) * a (.virt 12024) := by
  have c33504 := (publicBatchWrapper86_copies1047 a h).1
  have c33505 := (publicBatchWrapper86_copies1047 a h).2.1
  have c33506 := (publicBatchWrapper86_copies1047 a h).2.2.1
  have e_536_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_7
  simp only [← c33504, ← c33505, ← c33506] at e_536_7
  have hr := e_536_7
  linear_combination hr

theorem publicBatchWrapper86_f10371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 35) = a (.wire 61 35) * a (.virt 12026) := by
  have c33507 := (publicBatchWrapper86_copies1047 a h).2.2.2.1
  have c33508 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.1
  have c33509 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.1
  have e_536_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_8
  simp only [← c33507, ← c33508, ← c33509] at e_536_8
  have hr := e_536_8
  linear_combination hr

theorem publicBatchWrapper86_f10372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 39) = a (.wire 61 35) * a (.virt 12027) := by
  have c33510 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.1
  have c33511 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.1
  have c33512 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.1
  have e_536_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_9
  simp only [← c33510, ← c33511, ← c33512] at e_536_9
  have hr := e_536_9
  linear_combination hr

theorem publicBatchWrapper86_f10373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 43) = a (.wire 61 35) * a (.virt 12028) := by
  have c33513 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.1
  have c33514 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33515 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_10
  simp only [← c33513, ← c33514, ← c33515] at e_536_10
  have hr := e_536_10
  linear_combination hr

theorem publicBatchWrapper86_f10374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 47) = a (.wire 61 35) * a (.virt 12029) := by
  have c33516 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33517 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33518 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_11
  simp only [← c33516, ← c33517, ← c33518] at e_536_11
  have hr := e_536_11
  linear_combination hr

theorem publicBatchWrapper86_f10375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 51) = a (.wire 61 35) * a (.virt 12031) := by
  have c33519 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33520 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33521 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_12
  simp only [← c33519, ← c33520, ← c33521] at e_536_12
  have hr := e_536_12
  linear_combination hr

theorem publicBatchWrapper86_f10376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 55) = a (.wire 61 35) * a (.virt 12032) := by
  have c33522 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33523 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33524 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_13
  simp only [← c33522, ← c33523, ← c33524] at e_536_13
  have hr := e_536_13
  linear_combination hr

theorem publicBatchWrapper86_f10377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 59) = a (.wire 61 35) * a (.virt 12033) := by
  have c33525 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33526 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33527 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_14
  simp only [← c33525, ← c33526, ← c33527] at e_536_14
  have hr := e_536_14
  linear_combination hr

theorem publicBatchWrapper86_f10378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 63) = a (.wire 61 35) * a (.virt 12034) := by
  have c33528 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33529 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33530 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_15
  simp only [← c33528, ← c33529, ← c33530] at e_536_15
  have hr := e_536_15
  linear_combination hr

theorem publicBatchWrapper86_f10379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 67) = a (.wire 61 35) * a (.virt 12036) := by
  have c33531 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33532 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33533 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_16
  simp only [← c33531, ← c33532, ← c33533] at e_536_16
  have hr := e_536_16
  linear_combination hr

theorem publicBatchWrapper86_f10380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 71) = a (.wire 61 35) * a (.virt 12037) := by
  have c33534 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33535 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33536 := (publicBatchWrapper86_copies1048 a h).1
  have e_536_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_17
  simp only [← c33534, ← c33535, ← c33536] at e_536_17
  have hr := e_536_17
  linear_combination hr

theorem publicBatchWrapper86_f10381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 75) = a (.wire 61 35) * a (.virt 12038) := by
  have c33537 := (publicBatchWrapper86_copies1048 a h).2.1
  have c33538 := (publicBatchWrapper86_copies1048 a h).2.2.1
  have c33539 := (publicBatchWrapper86_copies1048 a h).2.2.2.1
  have e_536_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_18
  simp only [← c33537, ← c33538, ← c33539] at e_536_18
  have hr := e_536_18
  linear_combination hr

theorem publicBatchWrapper86_f10382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 79) = a (.wire 61 35) * a (.virt 12039) := by
  have c33540 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.1
  have c33541 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.1
  have c33542 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.1
  have e_536_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_19
  simp only [← c33540, ← c33541, ← c33542] at e_536_19
  have hr := e_536_19
  linear_combination hr

theorem publicBatchWrapper86_f10383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 3) = a (.wire 61 35) * a (.virt 12041) := by
  have c33543 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.1
  have c33544 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.1
  have c33545 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.1
  have e_537_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_0
  simp only [← c33543, ← c33544, ← c33545] at e_537_0
  have hr := e_537_0
  linear_combination hr

theorem publicBatchWrapper86_f10384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 7) = a (.wire 61 35) * a (.virt 12042) := by
  have c33546 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33547 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33548 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_1
  simp only [← c33546, ← c33547, ← c33548] at e_537_1
  have hr := e_537_1
  linear_combination hr

theorem publicBatchWrapper86_f10385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 11) = a (.wire 61 35) * a (.virt 12043) := by
  have c33549 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33550 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33551 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_2
  simp only [← c33549, ← c33550, ← c33551] at e_537_2
  have hr := e_537_2
  linear_combination hr

theorem publicBatchWrapper86_f10386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 15) = a (.wire 61 35) * a (.virt 12044) := by
  have c33552 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33553 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33554 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_3
  simp only [← c33552, ← c33553, ← c33554] at e_537_3
  have hr := e_537_3
  linear_combination hr

theorem publicBatchWrapper86_f10387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 19) = a (.wire 61 35) * a (.virt 12046) := by
  have c33555 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33556 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33557 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_4
  simp only [← c33555, ← c33556, ← c33557] at e_537_4
  have hr := e_537_4
  linear_combination hr

theorem publicBatchWrapper86_f10388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 23) = a (.wire 61 35) * a (.virt 12047) := by
  have c33558 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33559 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33560 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_5
  simp only [← c33558, ← c33559, ← c33560] at e_537_5
  have hr := e_537_5
  linear_combination hr

theorem publicBatchWrapper86_f10389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 27) = a (.wire 61 35) * a (.virt 12048) := by
  have c33561 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33562 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33563 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_6
  simp only [← c33561, ← c33562, ← c33563] at e_537_6
  have hr := e_537_6
  linear_combination hr

theorem publicBatchWrapper86_f10390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 31) = a (.wire 61 35) * a (.virt 12049) := by
  have c33564 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33565 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33566 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_7
  simp only [← c33564, ← c33565, ← c33566] at e_537_7
  have hr := e_537_7
  linear_combination hr

theorem publicBatchWrapper86_f10391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 35) = a (.wire 61 35) * a (.virt 12051) := by
  have c33567 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33568 := (publicBatchWrapper86_copies1049 a h).1
  have c33569 := (publicBatchWrapper86_copies1049 a h).2.1
  have e_537_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_8
  simp only [← c33567, ← c33568, ← c33569] at e_537_8
  have hr := e_537_8
  linear_combination hr

theorem publicBatchWrapper86_f10392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 39) = a (.wire 61 35) * a (.virt 12052) := by
  have c33570 := (publicBatchWrapper86_copies1049 a h).2.2.1
  have c33571 := (publicBatchWrapper86_copies1049 a h).2.2.2.1
  have c33572 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.1
  have e_537_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_9
  simp only [← c33570, ← c33571, ← c33572] at e_537_9
  have hr := e_537_9
  linear_combination hr

theorem publicBatchWrapper86_f10393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 43) = a (.wire 61 35) * a (.virt 12053) := by
  have c33573 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.1
  have c33574 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.1
  have c33575 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.1
  have e_537_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_10
  simp only [← c33573, ← c33574, ← c33575] at e_537_10
  have hr := e_537_10
  linear_combination hr

theorem publicBatchWrapper86_f10394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 47) = a (.wire 61 35) * a (.virt 12054) := by
  have c33576 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.1
  have c33577 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.1
  have c33578 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_537_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_11
  simp only [← c33576, ← c33577, ← c33578] at e_537_11
  have hr := e_537_11
  linear_combination hr

theorem publicBatchWrapper86_f10395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 51) = a (.wire 61 35) * a (.virt 12056) := by
  have c33579 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33580 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33581 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_12
  simp only [← c33579, ← c33580, ← c33581] at e_537_12
  have hr := e_537_12
  linear_combination hr

theorem publicBatchWrapper86_f10396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 55) = a (.wire 61 35) * a (.virt 12057) := by
  have c33582 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33583 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33584 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_13
  simp only [← c33582, ← c33583, ← c33584] at e_537_13
  have hr := e_537_13
  linear_combination hr

theorem publicBatchWrapper86_f10397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 59) = a (.wire 61 35) * a (.virt 12058) := by
  have c33585 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33586 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33587 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_14
  simp only [← c33585, ← c33586, ← c33587] at e_537_14
  have hr := e_537_14
  linear_combination hr

theorem publicBatchWrapper86_f10398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 63) = a (.wire 61 35) * a (.virt 12059) := by
  have c33588 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33589 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33590 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_15
  simp only [← c33588, ← c33589, ← c33590] at e_537_15
  have hr := e_537_15
  linear_combination hr

theorem publicBatchWrapper86_f10399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 67) = a (.wire 61 35) * a (.virt 12061) := by
  have c33591 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33592 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33593 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_16
  simp only [← c33591, ← c33592, ← c33593] at e_537_16
  have hr := e_537_16
  linear_combination hr

theorem publicBatchWrapper86_f10400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 71) = a (.wire 61 35) * a (.virt 12062) := by
  have c33594 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33595 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33596 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_17
  simp only [← c33594, ← c33595, ← c33596] at e_537_17
  have hr := e_537_17
  linear_combination hr

theorem publicBatchWrapper86_f10401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 75) = a (.wire 61 35) * a (.virt 12063) := by
  have c33597 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33598 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33599 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_537_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_18
  simp only [← c33597, ← c33598, ← c33599] at e_537_18
  have hr := e_537_18
  linear_combination hr

theorem publicBatchWrapper86_f10402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 79) = a (.wire 61 35) * a (.virt 12064) := by
  have c33600 := (publicBatchWrapper86_copies1050 a h).1
  have c33601 := (publicBatchWrapper86_copies1050 a h).2.1
  have c33602 := (publicBatchWrapper86_copies1050 a h).2.2.1
  have e_537_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_19
  simp only [← c33600, ← c33601, ← c33602] at e_537_19
  have hr := e_537_19
  linear_combination hr

theorem publicBatchWrapper86_f10403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 3) = a (.wire 61 35) * a (.virt 12066) := by
  have c33603 := (publicBatchWrapper86_copies1050 a h).2.2.2.1
  have c33604 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.1
  have c33605 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.1
  have e_538_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_0
  simp only [← c33603, ← c33604, ← c33605] at e_538_0
  have hr := e_538_0
  linear_combination hr

theorem publicBatchWrapper86_f10404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 7) = a (.wire 61 35) * a (.virt 12067) := by
  have c33606 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.1
  have c33607 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.1
  have c33608 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.1
  have e_538_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_1
  simp only [← c33606, ← c33607, ← c33608] at e_538_1
  have hr := e_538_1
  linear_combination hr

theorem publicBatchWrapper86_f10405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 11) = a (.wire 61 35) * a (.virt 12068) := by
  have c33609 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.1
  have c33610 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33611 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_2
  simp only [← c33609, ← c33610, ← c33611] at e_538_2
  have hr := e_538_2
  linear_combination hr

theorem publicBatchWrapper86_f10406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 15) = a (.wire 61 35) * a (.virt 12069) := by
  have c33612 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33613 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33614 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_3
  simp only [← c33612, ← c33613, ← c33614] at e_538_3
  have hr := e_538_3
  linear_combination hr

theorem publicBatchWrapper86_f10407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 19) = a (.wire 61 35) * a (.virt 12071) := by
  have c33615 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33616 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33617 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_4
  simp only [← c33615, ← c33616, ← c33617] at e_538_4
  have hr := e_538_4
  linear_combination hr

theorem publicBatchWrapper86_f10408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 23) = a (.wire 61 35) * a (.virt 12072) := by
  have c33618 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33619 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33620 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_5
  simp only [← c33618, ← c33619, ← c33620] at e_538_5
  have hr := e_538_5
  linear_combination hr

theorem publicBatchWrapper86_f10409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 27) = a (.wire 61 35) * a (.virt 12073) := by
  have c33621 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33622 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33623 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_6
  simp only [← c33621, ← c33622, ← c33623] at e_538_6
  have hr := e_538_6
  linear_combination hr

theorem publicBatchWrapper86_f10410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 31) = a (.wire 61 35) * a (.virt 12074) := by
  have c33624 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33625 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33626 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_7
  simp only [← c33624, ← c33625, ← c33626] at e_538_7
  have hr := e_538_7
  linear_combination hr

theorem publicBatchWrapper86_f10411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 35) = a (.wire 61 35) * a (.virt 12076) := by
  have c33627 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33628 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33629 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_8
  simp only [← c33627, ← c33628, ← c33629] at e_538_8
  have hr := e_538_8
  linear_combination hr

theorem publicBatchWrapper86_f10412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 39) = a (.wire 61 35) * a (.virt 12077) := by
  have c33630 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33631 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33632 := (publicBatchWrapper86_copies1051 a h).1
  have e_538_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_9
  simp only [← c33630, ← c33631, ← c33632] at e_538_9
  have hr := e_538_9
  linear_combination hr

theorem publicBatchWrapper86_f10413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 43) = a (.wire 61 35) * a (.virt 12078) := by
  have c33633 := (publicBatchWrapper86_copies1051 a h).2.1
  have c33634 := (publicBatchWrapper86_copies1051 a h).2.2.1
  have c33635 := (publicBatchWrapper86_copies1051 a h).2.2.2.1
  have e_538_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_10
  simp only [← c33633, ← c33634, ← c33635] at e_538_10
  have hr := e_538_10
  linear_combination hr

theorem publicBatchWrapper86_f10414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 47) = a (.wire 61 35) * a (.virt 12079) := by
  have c33636 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.1
  have c33637 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.1
  have c33638 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.1
  have e_538_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_11
  simp only [← c33636, ← c33637, ← c33638] at e_538_11
  have hr := e_538_11
  linear_combination hr

theorem publicBatchWrapper86_f10415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 51) = a (.wire 61 35) * a (.virt 12081) := by
  have c33639 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.1
  have c33640 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.1
  have c33641 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.1
  have e_538_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_12
  simp only [← c33639, ← c33640, ← c33641] at e_538_12
  have hr := e_538_12
  linear_combination hr

theorem publicBatchWrapper86_f10416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 55) = a (.wire 61 35) * a (.virt 12082) := by
  have c33642 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33643 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33644 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_13
  simp only [← c33642, ← c33643, ← c33644] at e_538_13
  have hr := e_538_13
  linear_combination hr

theorem publicBatchWrapper86_f10417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 59) = a (.wire 61 35) * a (.virt 12083) := by
  have c33645 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33646 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33647 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_14
  simp only [← c33645, ← c33646, ← c33647] at e_538_14
  have hr := e_538_14
  linear_combination hr

theorem publicBatchWrapper86_f10418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 63) = a (.wire 61 35) * a (.virt 12084) := by
  have c33648 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33649 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33650 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_15
  simp only [← c33648, ← c33649, ← c33650] at e_538_15
  have hr := e_538_15
  linear_combination hr

theorem publicBatchWrapper86_f10419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 67) = a (.wire 61 35) * a (.virt 12086) := by
  have c33651 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33652 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33653 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_16
  simp only [← c33651, ← c33652, ← c33653] at e_538_16
  have hr := e_538_16
  linear_combination hr

theorem publicBatchWrapper86_f10420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 71) = a (.wire 61 35) * a (.virt 12087) := by
  have c33654 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33655 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33656 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_17
  simp only [← c33654, ← c33655, ← c33656] at e_538_17
  have hr := e_538_17
  linear_combination hr

theorem publicBatchWrapper86_f10421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 75) = a (.wire 61 35) * a (.virt 12088) := by
  have c33657 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33658 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33659 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_18
  simp only [← c33657, ← c33658, ← c33659] at e_538_18
  have hr := e_538_18
  linear_combination hr

theorem publicBatchWrapper86_f10422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 79) = a (.wire 61 35) * a (.virt 12089) := by
  have c33660 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33661 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33662 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_19
  simp only [← c33660, ← c33661, ← c33662] at e_538_19
  have hr := e_538_19
  linear_combination hr

theorem publicBatchWrapper86_f10423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 3) = a (.wire 61 35) * a (.virt 12091) := by
  have c33663 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33664 := (publicBatchWrapper86_copies1052 a h).1
  have c33665 := (publicBatchWrapper86_copies1052 a h).2.1
  have e_539_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_0
  simp only [← c33663, ← c33664, ← c33665] at e_539_0
  have hr := e_539_0
  linear_combination hr

theorem publicBatchWrapper86_f10424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 7) = a (.wire 61 35) * a (.virt 12092) := by
  have c33666 := (publicBatchWrapper86_copies1052 a h).2.2.1
  have c33667 := (publicBatchWrapper86_copies1052 a h).2.2.2.1
  have c33668 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.1
  have e_539_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_1
  simp only [← c33666, ← c33667, ← c33668] at e_539_1
  have hr := e_539_1
  linear_combination hr

theorem publicBatchWrapper86_f10425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 11) = a (.wire 61 35) * a (.virt 12093) := by
  have c33669 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.1
  have c33670 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.1
  have c33671 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.1
  have e_539_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_2
  simp only [← c33669, ← c33670, ← c33671] at e_539_2
  have hr := e_539_2
  linear_combination hr

theorem publicBatchWrapper86_f10426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 15) = a (.wire 61 35) * a (.virt 12094) := by
  have c33672 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.1
  have c33673 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.1
  have c33674 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_539_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_3
  simp only [← c33672, ← c33673, ← c33674] at e_539_3
  have hr := e_539_3
  linear_combination hr

theorem publicBatchWrapper86_f10427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 19) = a (.wire 61 35) * a (.virt 12096) := by
  have c33675 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33676 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33677 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_4
  simp only [← c33675, ← c33676, ← c33677] at e_539_4
  have hr := e_539_4
  linear_combination hr

theorem publicBatchWrapper86_f10428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 23) = a (.wire 61 35) * a (.virt 12097) := by
  have c33678 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33679 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33680 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_5
  simp only [← c33678, ← c33679, ← c33680] at e_539_5
  have hr := e_539_5
  linear_combination hr

theorem publicBatchWrapper86_f10429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 27) = a (.wire 61 35) * a (.virt 12098) := by
  have c33681 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33682 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33683 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_6
  simp only [← c33681, ← c33682, ← c33683] at e_539_6
  have hr := e_539_6
  linear_combination hr

theorem publicBatchWrapper86_f10430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 31) = a (.wire 61 35) * a (.virt 12099) := by
  have c33684 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33685 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33686 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_7
  simp only [← c33684, ← c33685, ← c33686] at e_539_7
  have hr := e_539_7
  linear_combination hr

theorem publicBatchWrapper86_f10431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 35) = a (.wire 61 35) * a (.virt 12101) := by
  have c33687 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33688 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33689 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_8
  simp only [← c33687, ← c33688, ← c33689] at e_539_8
  have hr := e_539_8
  linear_combination hr

theorem publicBatchWrapper86_f10432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 39) = a (.wire 61 35) * a (.virt 12102) := by
  have c33690 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33691 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33692 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_9
  simp only [← c33690, ← c33691, ← c33692] at e_539_9
  have hr := e_539_9
  linear_combination hr

theorem publicBatchWrapper86_f10433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 43) = a (.wire 61 35) * a (.virt 12103) := by
  have c33693 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33694 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33695 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_539_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_10
  simp only [← c33693, ← c33694, ← c33695] at e_539_10
  have hr := e_539_10
  linear_combination hr

theorem publicBatchWrapper86_f10434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 47) = a (.wire 61 35) * a (.virt 12104) := by
  have c33696 := (publicBatchWrapper86_copies1053 a h).1
  have c33697 := (publicBatchWrapper86_copies1053 a h).2.1
  have c33698 := (publicBatchWrapper86_copies1053 a h).2.2.1
  have e_539_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_11
  simp only [← c33696, ← c33697, ← c33698] at e_539_11
  have hr := e_539_11
  linear_combination hr

theorem publicBatchWrapper86_f10435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 51) = a (.wire 61 35) * a (.virt 12106) := by
  have c33699 := (publicBatchWrapper86_copies1053 a h).2.2.2.1
  have c33700 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.1
  have c33701 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.1
  have e_539_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_12
  simp only [← c33699, ← c33700, ← c33701] at e_539_12
  have hr := e_539_12
  linear_combination hr

theorem publicBatchWrapper86_f10436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 55) = a (.wire 61 35) * a (.virt 12107) := by
  have c33702 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.1
  have c33703 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.1
  have c33704 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.1
  have e_539_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_13
  simp only [← c33702, ← c33703, ← c33704] at e_539_13
  have hr := e_539_13
  linear_combination hr

theorem publicBatchWrapper86_f10437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 59) = a (.wire 61 35) * a (.virt 12108) := by
  have c33705 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.1
  have c33706 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33707 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_14
  simp only [← c33705, ← c33706, ← c33707] at e_539_14
  have hr := e_539_14
  linear_combination hr

theorem publicBatchWrapper86_f10438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 63) = a (.wire 61 35) * a (.virt 12109) := by
  have c33708 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33709 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33710 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_15
  simp only [← c33708, ← c33709, ← c33710] at e_539_15
  have hr := e_539_15
  linear_combination hr

theorem publicBatchWrapper86_f10439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 67) = a (.wire 61 35) * a (.virt 12111) := by
  have c33711 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33712 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33713 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_16
  simp only [← c33711, ← c33712, ← c33713] at e_539_16
  have hr := e_539_16
  linear_combination hr

theorem publicBatchWrapper86_f10440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 71) = a (.wire 61 35) * a (.virt 12112) := by
  have c33714 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33715 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33716 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_17
  simp only [← c33714, ← c33715, ← c33716] at e_539_17
  have hr := e_539_17
  linear_combination hr

theorem publicBatchWrapper86_f10441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 75) = a (.wire 61 35) * a (.virt 12113) := by
  have c33717 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33718 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33719 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_18
  simp only [← c33717, ← c33718, ← c33719] at e_539_18
  have hr := e_539_18
  linear_combination hr

theorem publicBatchWrapper86_f10442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 79) = a (.wire 61 35) * a (.virt 12114) := by
  have c33720 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33721 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33722 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_19
  simp only [← c33720, ← c33721, ← c33722] at e_539_19
  have hr := e_539_19
  linear_combination hr

theorem publicBatchWrapper86_f10443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 3) = a (.wire 61 35) * a (.virt 12116) := by
  have c33723 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33724 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33725 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_0
  simp only [← c33723, ← c33724, ← c33725] at e_540_0
  have hr := e_540_0
  linear_combination hr

theorem publicBatchWrapper86_f10444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 7) = a (.wire 61 35) * a (.virt 12117) := by
  have c33726 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33727 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33728 := (publicBatchWrapper86_copies1054 a h).1
  have e_540_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_1
  simp only [← c33726, ← c33727, ← c33728] at e_540_1
  have hr := e_540_1
  linear_combination hr

theorem publicBatchWrapper86_f10445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 11) = a (.wire 61 35) * a (.virt 12118) := by
  have c33729 := (publicBatchWrapper86_copies1054 a h).2.1
  have c33730 := (publicBatchWrapper86_copies1054 a h).2.2.1
  have c33731 := (publicBatchWrapper86_copies1054 a h).2.2.2.1
  have e_540_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_2
  simp only [← c33729, ← c33730, ← c33731] at e_540_2
  have hr := e_540_2
  linear_combination hr

theorem publicBatchWrapper86_f10446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 15) = a (.wire 61 35) * a (.virt 12119) := by
  have c33732 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.1
  have c33733 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.1
  have c33734 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.1
  have e_540_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_3
  simp only [← c33732, ← c33733, ← c33734] at e_540_3
  have hr := e_540_3
  linear_combination hr

theorem publicBatchWrapper86_f10447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 19) = a (.wire 61 35) * a (.virt 12121) := by
  have c33735 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.1
  have c33736 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.1
  have c33737 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.1
  have e_540_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_4
  simp only [← c33735, ← c33736, ← c33737] at e_540_4
  have hr := e_540_4
  linear_combination hr

theorem publicBatchWrapper86_f10448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 23) = a (.wire 61 35) * a (.virt 12122) := by
  have c33738 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33739 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33740 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_5
  simp only [← c33738, ← c33739, ← c33740] at e_540_5
  have hr := e_540_5
  linear_combination hr

theorem publicBatchWrapper86_f10449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 27) = a (.wire 61 35) * a (.virt 12123) := by
  have c33741 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33742 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33743 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_6
  simp only [← c33741, ← c33742, ← c33743] at e_540_6
  have hr := e_540_6
  linear_combination hr

theorem publicBatchWrapper86_f10450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 31) = a (.wire 61 35) * a (.virt 12124) := by
  have c33744 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33745 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33746 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_7
  simp only [← c33744, ← c33745, ← c33746] at e_540_7
  have hr := e_540_7
  linear_combination hr

theorem publicBatchWrapper86_f10451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 35) = a (.wire 61 35) * a (.virt 12126) := by
  have c33747 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33748 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33749 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_8
  simp only [← c33747, ← c33748, ← c33749] at e_540_8
  have hr := e_540_8
  linear_combination hr

theorem publicBatchWrapper86_f10452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 39) = a (.wire 61 35) * a (.virt 12127) := by
  have c33750 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33751 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33752 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_9
  simp only [← c33750, ← c33751, ← c33752] at e_540_9
  have hr := e_540_9
  linear_combination hr

theorem publicBatchWrapper86_f10453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 43) = a (.wire 61 35) * a (.virt 12128) := by
  have c33753 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33754 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33755 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_10
  simp only [← c33753, ← c33754, ← c33755] at e_540_10
  have hr := e_540_10
  linear_combination hr

theorem publicBatchWrapper86_f10454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 47) = a (.wire 61 35) * a (.virt 12129) := by
  have c33756 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33757 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33758 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_11
  simp only [← c33756, ← c33757, ← c33758] at e_540_11
  have hr := e_540_11
  linear_combination hr

theorem publicBatchWrapper86_f10455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 51) = a (.wire 61 35) * a (.virt 12131) := by
  have c33759 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33760 := (publicBatchWrapper86_copies1055 a h).1
  have c33761 := (publicBatchWrapper86_copies1055 a h).2.1
  have e_540_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_12
  simp only [← c33759, ← c33760, ← c33761] at e_540_12
  have hr := e_540_12
  linear_combination hr

theorem publicBatchWrapper86_f10456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 55) = a (.wire 61 35) * a (.virt 12132) := by
  have c33762 := (publicBatchWrapper86_copies1055 a h).2.2.1
  have c33763 := (publicBatchWrapper86_copies1055 a h).2.2.2.1
  have c33764 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.1
  have e_540_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_13
  simp only [← c33762, ← c33763, ← c33764] at e_540_13
  have hr := e_540_13
  linear_combination hr

theorem publicBatchWrapper86_f10457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 59) = a (.wire 61 35) * a (.virt 12133) := by
  have c33765 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.1
  have c33766 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.1
  have c33767 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.1
  have e_540_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_14
  simp only [← c33765, ← c33766, ← c33767] at e_540_14
  have hr := e_540_14
  linear_combination hr

theorem publicBatchWrapper86_f10458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 63) = a (.wire 61 35) * a (.virt 12134) := by
  have c33768 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.1
  have c33769 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.1
  have c33770 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_540_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_15
  simp only [← c33768, ← c33769, ← c33770] at e_540_15
  have hr := e_540_15
  linear_combination hr

theorem publicBatchWrapper86_f10459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 67) = a (.wire 61 35) * a (.virt 12136) := by
  have c33771 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33772 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33773 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_16
  simp only [← c33771, ← c33772, ← c33773] at e_540_16
  have hr := e_540_16
  linear_combination hr

theorem publicBatchWrapper86_f10460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 71) = a (.wire 61 35) * a (.virt 12137) := by
  have c33774 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33775 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33776 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_17
  simp only [← c33774, ← c33775, ← c33776] at e_540_17
  have hr := e_540_17
  linear_combination hr

theorem publicBatchWrapper86_f10461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 75) = a (.wire 61 35) * a (.virt 12138) := by
  have c33777 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33778 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33779 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_18
  simp only [← c33777, ← c33778, ← c33779] at e_540_18
  have hr := e_540_18
  linear_combination hr

theorem publicBatchWrapper86_f10462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 79) = a (.wire 61 35) * a (.virt 12139) := by
  have c33780 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33781 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33782 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_19
  simp only [← c33780, ← c33781, ← c33782] at e_540_19
  have hr := e_540_19
  linear_combination hr

theorem publicBatchWrapper86_f10463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 3) = a (.wire 61 35) * a (.virt 12141) := by
  have c33783 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33784 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33785 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_0
  simp only [← c33783, ← c33784, ← c33785] at e_541_0
  have hr := e_541_0
  linear_combination hr

theorem publicBatchWrapper86_f10464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 7) = a (.wire 61 35) * a (.virt 12142) := by
  have c33786 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33787 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33788 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_1
  simp only [← c33786, ← c33787, ← c33788] at e_541_1
  have hr := e_541_1
  linear_combination hr

theorem publicBatchWrapper86_f10465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 11) = a (.wire 61 35) * a (.virt 12143) := by
  have c33789 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33790 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33791 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_541_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_2
  simp only [← c33789, ← c33790, ← c33791] at e_541_2
  have hr := e_541_2
  linear_combination hr

theorem publicBatchWrapper86_f10466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 15) = a (.wire 61 35) * a (.virt 12144) := by
  have c33792 := (publicBatchWrapper86_copies1056 a h).1
  have c33793 := (publicBatchWrapper86_copies1056 a h).2.1
  have c33794 := (publicBatchWrapper86_copies1056 a h).2.2.1
  have e_541_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_3
  simp only [← c33792, ← c33793, ← c33794] at e_541_3
  have hr := e_541_3
  linear_combination hr

theorem publicBatchWrapper86_f10467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 19) = a (.wire 61 35) * a (.virt 12146) := by
  have c33795 := (publicBatchWrapper86_copies1056 a h).2.2.2.1
  have c33796 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.1
  have c33797 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.1
  have e_541_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_4
  simp only [← c33795, ← c33796, ← c33797] at e_541_4
  have hr := e_541_4
  linear_combination hr

theorem publicBatchWrapper86_f10468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 23) = a (.wire 61 35) * a (.virt 12147) := by
  have c33798 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.1
  have c33799 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.1
  have c33800 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.1
  have e_541_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_5
  simp only [← c33798, ← c33799, ← c33800] at e_541_5
  have hr := e_541_5
  linear_combination hr

theorem publicBatchWrapper86_f10469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 27) = a (.wire 61 35) * a (.virt 12148) := by
  have c33801 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.1
  have c33802 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33803 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_6
  simp only [← c33801, ← c33802, ← c33803] at e_541_6
  have hr := e_541_6
  linear_combination hr

theorem publicBatchWrapper86_f10470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 31) = a (.wire 61 35) * a (.virt 12149) := by
  have c33804 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33805 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33806 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_7
  simp only [← c33804, ← c33805, ← c33806] at e_541_7
  have hr := e_541_7
  linear_combination hr

theorem publicBatchWrapper86_f10471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 35) = a (.wire 61 35) * a (.virt 12151) := by
  have c33807 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33808 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33809 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_8
  simp only [← c33807, ← c33808, ← c33809] at e_541_8
  have hr := e_541_8
  linear_combination hr

theorem publicBatchWrapper86_f10472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 39) = a (.wire 61 35) * a (.virt 12152) := by
  have c33810 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33811 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33812 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_9
  simp only [← c33810, ← c33811, ← c33812] at e_541_9
  have hr := e_541_9
  linear_combination hr

theorem publicBatchWrapper86_f10473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 43) = a (.wire 61 35) * a (.virt 12153) := by
  have c33813 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33814 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33815 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_10
  simp only [← c33813, ← c33814, ← c33815] at e_541_10
  have hr := e_541_10
  linear_combination hr

theorem publicBatchWrapper86_f10474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 47) = a (.wire 61 35) * a (.virt 12154) := by
  have c33816 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33817 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33818 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_11
  simp only [← c33816, ← c33817, ← c33818] at e_541_11
  have hr := e_541_11
  linear_combination hr

theorem publicBatchWrapper86_f10475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 51) = a (.wire 61 35) * a (.virt 12156) := by
  have c33819 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33820 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33821 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_12
  simp only [← c33819, ← c33820, ← c33821] at e_541_12
  have hr := e_541_12
  linear_combination hr

theorem publicBatchWrapper86_f10476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 55) = a (.wire 61 35) * a (.virt 12157) := by
  have c33822 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33823 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33824 := (publicBatchWrapper86_copies1057 a h).1
  have e_541_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_13
  simp only [← c33822, ← c33823, ← c33824] at e_541_13
  have hr := e_541_13
  linear_combination hr

theorem publicBatchWrapper86_f10477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 59) = a (.wire 61 35) * a (.virt 12158) := by
  have c33825 := (publicBatchWrapper86_copies1057 a h).2.1
  have c33826 := (publicBatchWrapper86_copies1057 a h).2.2.1
  have c33827 := (publicBatchWrapper86_copies1057 a h).2.2.2.1
  have e_541_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_14
  simp only [← c33825, ← c33826, ← c33827] at e_541_14
  have hr := e_541_14
  linear_combination hr

theorem publicBatchWrapper86_f10478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 63) = a (.wire 61 35) * a (.virt 12159) := by
  have c33828 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.1
  have c33829 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.1
  have c33830 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.1
  have e_541_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_15
  simp only [← c33828, ← c33829, ← c33830] at e_541_15
  have hr := e_541_15
  linear_combination hr

theorem publicBatchWrapper86_f10479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 67) = a (.wire 61 35) * a (.virt 12161) := by
  have c33831 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.1
  have c33832 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.1
  have c33833 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.1
  have e_541_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_16
  simp only [← c33831, ← c33832, ← c33833] at e_541_16
  have hr := e_541_16
  linear_combination hr

theorem publicBatchWrapper86_f10480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 71) = a (.wire 61 35) * a (.virt 12162) := by
  have c33834 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33835 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33836 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_17
  simp only [← c33834, ← c33835, ← c33836] at e_541_17
  have hr := e_541_17
  linear_combination hr

theorem publicBatchWrapper86_f10481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 75) = a (.wire 61 35) * a (.virt 12163) := by
  have c33837 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33838 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33839 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_18
  simp only [← c33837, ← c33838, ← c33839] at e_541_18
  have hr := e_541_18
  linear_combination hr

theorem publicBatchWrapper86_f10482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 79) = a (.wire 61 35) * a (.virt 12164) := by
  have c33840 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33841 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33842 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_19
  simp only [← c33840, ← c33841, ← c33842] at e_541_19
  have hr := e_541_19
  linear_combination hr

theorem publicBatchWrapper86_f10483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 3) = a (.wire 61 35) * a (.virt 12166) := by
  have c33843 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33844 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33845 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_0
  simp only [← c33843, ← c33844, ← c33845] at e_542_0
  have hr := e_542_0
  linear_combination hr

theorem publicBatchWrapper86_f10484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 7) = a (.wire 61 35) * a (.virt 12167) := by
  have c33846 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33847 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33848 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_1
  simp only [← c33846, ← c33847, ← c33848] at e_542_1
  have hr := e_542_1
  linear_combination hr

theorem publicBatchWrapper86_f10485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 11) = a (.wire 61 35) * a (.virt 12168) := by
  have c33849 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33850 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33851 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_2
  simp only [← c33849, ← c33850, ← c33851] at e_542_2
  have hr := e_542_2
  linear_combination hr

theorem publicBatchWrapper86_f10486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 15) = a (.wire 61 35) * a (.virt 12169) := by
  have c33852 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33853 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33854 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_3
  simp only [← c33852, ← c33853, ← c33854] at e_542_3
  have hr := e_542_3
  linear_combination hr

theorem publicBatchWrapper86_f10487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 19) = a (.wire 61 71) * a (.virt 12211) := by
  have c33855 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33856 := (publicBatchWrapper86_copies1058 a h).1
  have c33857 := (publicBatchWrapper86_copies1058 a h).2.1
  have e_542_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_4
  simp only [← c33855, ← c33856, ← c33857] at e_542_4
  have hr := e_542_4
  linear_combination hr

theorem publicBatchWrapper86_f10488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 23) = a (.wire 61 71) * a (.virt 12212) := by
  have c33858 := (publicBatchWrapper86_copies1058 a h).2.2.1
  have c33859 := (publicBatchWrapper86_copies1058 a h).2.2.2.1
  have c33860 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.1
  have e_542_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_5
  simp only [← c33858, ← c33859, ← c33860] at e_542_5
  have hr := e_542_5
  linear_combination hr

theorem publicBatchWrapper86_f10489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 27) = a (.wire 61 71) * a (.virt 12213) := by
  have c33861 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.1
  have c33862 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.1
  have c33863 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.1
  have e_542_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_6
  simp only [← c33861, ← c33862, ← c33863] at e_542_6
  have hr := e_542_6
  linear_combination hr

theorem publicBatchWrapper86_f10490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 31) = a (.wire 61 71) * a (.virt 12214) := by
  have c33864 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.1
  have c33865 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.1
  have c33866 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_542_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_7
  simp only [← c33864, ← c33865, ← c33866] at e_542_7
  have hr := e_542_7
  linear_combination hr

theorem publicBatchWrapper86_f10491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 35) = a (.wire 61 71) * a (.virt 12216) := by
  have c33867 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33868 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33869 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_8
  simp only [← c33867, ← c33868, ← c33869] at e_542_8
  have hr := e_542_8
  linear_combination hr

theorem publicBatchWrapper86_f10492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 39) = a (.wire 61 71) * a (.virt 12217) := by
  have c33870 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33871 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33872 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_9
  simp only [← c33870, ← c33871, ← c33872] at e_542_9
  have hr := e_542_9
  linear_combination hr

theorem publicBatchWrapper86_f10493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 43) = a (.wire 61 71) * a (.virt 12218) := by
  have c33873 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33874 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33875 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_10
  simp only [← c33873, ← c33874, ← c33875] at e_542_10
  have hr := e_542_10
  linear_combination hr

theorem publicBatchWrapper86_f10494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 47) = a (.wire 61 71) * a (.virt 12219) := by
  have c33876 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33877 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33878 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_11
  simp only [← c33876, ← c33877, ← c33878] at e_542_11
  have hr := e_542_11
  linear_combination hr

theorem publicBatchWrapper86_f10495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 51) = a (.wire 61 71) * a (.virt 12221) := by
  have c33879 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33880 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33881 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_12
  simp only [← c33879, ← c33880, ← c33881] at e_542_12
  have hr := e_542_12
  linear_combination hr

theorem publicBatchWrapper86_f10496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 55) = a (.wire 61 71) * a (.virt 12222) := by
  have c33882 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33883 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33884 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_13
  simp only [← c33882, ← c33883, ← c33884] at e_542_13
  have hr := e_542_13
  linear_combination hr

theorem publicBatchWrapper86_f10497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 59) = a (.wire 61 71) * a (.virt 12223) := by
  have c33885 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33886 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33887 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_542_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_14
  simp only [← c33885, ← c33886, ← c33887] at e_542_14
  have hr := e_542_14
  linear_combination hr

theorem publicBatchWrapper86_f10498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 63) = a (.wire 61 71) * a (.virt 12224) := by
  have c33888 := (publicBatchWrapper86_copies1059 a h).1
  have c33889 := (publicBatchWrapper86_copies1059 a h).2.1
  have c33890 := (publicBatchWrapper86_copies1059 a h).2.2.1
  have e_542_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_15
  simp only [← c33888, ← c33889, ← c33890] at e_542_15
  have hr := e_542_15
  linear_combination hr

theorem publicBatchWrapper86_f10499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 67) = a (.wire 61 71) * a (.virt 12226) := by
  have c33891 := (publicBatchWrapper86_copies1059 a h).2.2.2.1
  have c33892 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.1
  have c33893 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.1
  have e_542_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_16
  simp only [← c33891, ← c33892, ← c33893] at e_542_16
  have hr := e_542_16
  linear_combination hr

theorem publicBatchWrapper86_f10500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 71) = a (.wire 61 71) * a (.virt 12227) := by
  have c33894 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.1
  have c33895 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.1
  have c33896 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.1
  have e_542_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_17
  simp only [← c33894, ← c33895, ← c33896] at e_542_17
  have hr := e_542_17
  linear_combination hr

theorem publicBatchWrapper86_f10501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 75) = a (.wire 61 71) * a (.virt 12228) := by
  have c33897 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.1
  have c33898 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33899 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_18
  simp only [← c33897, ← c33898, ← c33899] at e_542_18
  have hr := e_542_18
  linear_combination hr

theorem publicBatchWrapper86_f10502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 79) = a (.wire 61 71) * a (.virt 12229) := by
  have c33900 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33901 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33902 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_19
  simp only [← c33900, ← c33901, ← c33902] at e_542_19
  have hr := e_542_19
  linear_combination hr

theorem publicBatchWrapper86_f10503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 3) = a (.wire 61 71) * a (.virt 12231) := by
  have c33903 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33904 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33905 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_0
  simp only [← c33903, ← c33904, ← c33905] at e_543_0
  have hr := e_543_0
  linear_combination hr

theorem publicBatchWrapper86_f10504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 7) = a (.wire 61 71) * a (.virt 12232) := by
  have c33906 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33907 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33908 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_1
  simp only [← c33906, ← c33907, ← c33908] at e_543_1
  have hr := e_543_1
  linear_combination hr

theorem publicBatchWrapper86_f10505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 11) = a (.wire 61 71) * a (.virt 12233) := by
  have c33909 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33910 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33911 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_2
  simp only [← c33909, ← c33910, ← c33911] at e_543_2
  have hr := e_543_2
  linear_combination hr

theorem publicBatchWrapper86_f10506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 15) = a (.wire 61 71) * a (.virt 12234) := by
  have c33912 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33913 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33914 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_3
  simp only [← c33912, ← c33913, ← c33914] at e_543_3
  have hr := e_543_3
  linear_combination hr

theorem publicBatchWrapper86_f10507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 19) = a (.wire 61 71) * a (.virt 12236) := by
  have c33915 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33916 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33917 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_4
  simp only [← c33915, ← c33916, ← c33917] at e_543_4
  have hr := e_543_4
  linear_combination hr

theorem publicBatchWrapper86_f10508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 23) = a (.wire 61 71) * a (.virt 12237) := by
  have c33918 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33919 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33920 := (publicBatchWrapper86_copies1060 a h).1
  have e_543_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_5
  simp only [← c33918, ← c33919, ← c33920] at e_543_5
  have hr := e_543_5
  linear_combination hr

theorem publicBatchWrapper86_f10509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 27) = a (.wire 61 71) * a (.virt 12238) := by
  have c33921 := (publicBatchWrapper86_copies1060 a h).2.1
  have c33922 := (publicBatchWrapper86_copies1060 a h).2.2.1
  have c33923 := (publicBatchWrapper86_copies1060 a h).2.2.2.1
  have e_543_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_6
  simp only [← c33921, ← c33922, ← c33923] at e_543_6
  have hr := e_543_6
  linear_combination hr

theorem publicBatchWrapper86_f10510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 31) = a (.wire 61 71) * a (.virt 12239) := by
  have c33924 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.1
  have c33925 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.1
  have c33926 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.1
  have e_543_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_7
  simp only [← c33924, ← c33925, ← c33926] at e_543_7
  have hr := e_543_7
  linear_combination hr

theorem publicBatchWrapper86_f10511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 35) = a (.wire 61 71) * a (.virt 12241) := by
  have c33927 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.1
  have c33928 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.1
  have c33929 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.1
  have e_543_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_8
  simp only [← c33927, ← c33928, ← c33929] at e_543_8
  have hr := e_543_8
  linear_combination hr

theorem publicBatchWrapper86_f10512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 39) = a (.wire 61 71) * a (.virt 12242) := by
  have c33930 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33931 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33932 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_9
  simp only [← c33930, ← c33931, ← c33932] at e_543_9
  have hr := e_543_9
  linear_combination hr

theorem publicBatchWrapper86_f10513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 43) = a (.wire 61 71) * a (.virt 12243) := by
  have c33933 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33934 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33935 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_10
  simp only [← c33933, ← c33934, ← c33935] at e_543_10
  have hr := e_543_10
  linear_combination hr

theorem publicBatchWrapper86_f10514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 47) = a (.wire 61 71) * a (.virt 12244) := by
  have c33936 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33937 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33938 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_11
  simp only [← c33936, ← c33937, ← c33938] at e_543_11
  have hr := e_543_11
  linear_combination hr

theorem publicBatchWrapper86_f10515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 51) = a (.wire 61 71) * a (.virt 12246) := by
  have c33939 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33940 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33941 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_12
  simp only [← c33939, ← c33940, ← c33941] at e_543_12
  have hr := e_543_12
  linear_combination hr

theorem publicBatchWrapper86_f10516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 55) = a (.wire 61 71) * a (.virt 12247) := by
  have c33942 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33943 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33944 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_13
  simp only [← c33942, ← c33943, ← c33944] at e_543_13
  have hr := e_543_13
  linear_combination hr

theorem publicBatchWrapper86_f10517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 59) = a (.wire 61 71) * a (.virt 12248) := by
  have c33945 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33946 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33947 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_14
  simp only [← c33945, ← c33946, ← c33947] at e_543_14
  have hr := e_543_14
  linear_combination hr

theorem publicBatchWrapper86_f10518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 63) = a (.wire 61 71) * a (.virt 12249) := by
  have c33948 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33949 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33950 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_15
  simp only [← c33948, ← c33949, ← c33950] at e_543_15
  have hr := e_543_15
  linear_combination hr

theorem publicBatchWrapper86_f10519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 67) = a (.wire 61 71) * a (.virt 12251) := by
  have c33951 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33952 := (publicBatchWrapper86_copies1061 a h).1
  have c33953 := (publicBatchWrapper86_copies1061 a h).2.1
  have e_543_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_16
  simp only [← c33951, ← c33952, ← c33953] at e_543_16
  have hr := e_543_16
  linear_combination hr

theorem publicBatchWrapper86_f10520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 71) = a (.wire 61 71) * a (.virt 12252) := by
  have c33954 := (publicBatchWrapper86_copies1061 a h).2.2.1
  have c33955 := (publicBatchWrapper86_copies1061 a h).2.2.2.1
  have c33956 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.1
  have e_543_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_17
  simp only [← c33954, ← c33955, ← c33956] at e_543_17
  have hr := e_543_17
  linear_combination hr

theorem publicBatchWrapper86_f10521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 75) = a (.wire 61 71) * a (.virt 12253) := by
  have c33957 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.1
  have c33958 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.1
  have c33959 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.1
  have e_543_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_18
  simp only [← c33957, ← c33958, ← c33959] at e_543_18
  have hr := e_543_18
  linear_combination hr

theorem publicBatchWrapper86_f10522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 79) = a (.wire 61 71) * a (.virt 12254) := by
  have c33960 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.1
  have c33961 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.1
  have c33962 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_543_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_19
  simp only [← c33960, ← c33961, ← c33962] at e_543_19
  have hr := e_543_19
  linear_combination hr

theorem publicBatchWrapper86_f10523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 3) = a (.wire 61 71) * a (.virt 12256) := by
  have c33963 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33964 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33965 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_0
  simp only [← c33963, ← c33964, ← c33965] at e_544_0
  have hr := e_544_0
  linear_combination hr

theorem publicBatchWrapper86_f10524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 7) = a (.wire 61 71) * a (.virt 12257) := by
  have c33966 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33967 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33968 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_1
  simp only [← c33966, ← c33967, ← c33968] at e_544_1
  have hr := e_544_1
  linear_combination hr

theorem publicBatchWrapper86_f10525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 11) = a (.wire 61 71) * a (.virt 12258) := by
  have c33969 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33970 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33971 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_2
  simp only [← c33969, ← c33970, ← c33971] at e_544_2
  have hr := e_544_2
  linear_combination hr

theorem publicBatchWrapper86_f10526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 15) = a (.wire 61 71) * a (.virt 12259) := by
  have c33972 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33973 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33974 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_3
  simp only [← c33972, ← c33973, ← c33974] at e_544_3
  have hr := e_544_3
  linear_combination hr

theorem publicBatchWrapper86_f10527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 19) = a (.wire 61 71) * a (.virt 12261) := by
  have c33975 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33976 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33977 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_4
  simp only [← c33975, ← c33976, ← c33977] at e_544_4
  have hr := e_544_4
  linear_combination hr

theorem publicBatchWrapper86_f10528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 23) = a (.wire 61 71) * a (.virt 12262) := by
  have c33978 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33979 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33980 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_5
  simp only [← c33978, ← c33979, ← c33980] at e_544_5
  have hr := e_544_5
  linear_combination hr

theorem publicBatchWrapper86_f10529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 27) = a (.wire 61 71) * a (.virt 12263) := by
  have c33981 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33982 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33983 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_544_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_6
  simp only [← c33981, ← c33982, ← c33983] at e_544_6
  have hr := e_544_6
  linear_combination hr

theorem publicBatchWrapper86_f10530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 31) = a (.wire 61 71) * a (.virt 12264) := by
  have c33984 := (publicBatchWrapper86_copies1062 a h).1
  have c33985 := (publicBatchWrapper86_copies1062 a h).2.1
  have c33986 := (publicBatchWrapper86_copies1062 a h).2.2.1
  have e_544_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_7
  simp only [← c33984, ← c33985, ← c33986] at e_544_7
  have hr := e_544_7
  linear_combination hr

theorem publicBatchWrapper86_f10531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 35) = a (.wire 61 71) * a (.virt 12266) := by
  have c33987 := (publicBatchWrapper86_copies1062 a h).2.2.2.1
  have c33988 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.1
  have c33989 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.1
  have e_544_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_8
  simp only [← c33987, ← c33988, ← c33989] at e_544_8
  have hr := e_544_8
  linear_combination hr

theorem publicBatchWrapper86_f10532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 39) = a (.wire 61 71) * a (.virt 12267) := by
  have c33990 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.1
  have c33991 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.1
  have c33992 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.1
  have e_544_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_9
  simp only [← c33990, ← c33991, ← c33992] at e_544_9
  have hr := e_544_9
  linear_combination hr

theorem publicBatchWrapper86_f10533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 43) = a (.wire 61 71) * a (.virt 12268) := by
  have c33993 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.1
  have c33994 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33995 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_10
  simp only [← c33993, ← c33994, ← c33995] at e_544_10
  have hr := e_544_10
  linear_combination hr

theorem publicBatchWrapper86_f10534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 47) = a (.wire 61 71) * a (.virt 12269) := by
  have c33996 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33997 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33998 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_11
  simp only [← c33996, ← c33997, ← c33998] at e_544_11
  have hr := e_544_11
  linear_combination hr

theorem publicBatchWrapper86_f10535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 51) = a (.wire 61 71) * a (.virt 12271) := by
  have c33999 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34000 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34001 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_12
  simp only [← c33999, ← c34000, ← c34001] at e_544_12
  have hr := e_544_12
  linear_combination hr

theorem publicBatchWrapper86_f10536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 55) = a (.wire 61 71) * a (.virt 12272) := by
  have c34002 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34003 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34004 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_13
  simp only [← c34002, ← c34003, ← c34004] at e_544_13
  have hr := e_544_13
  linear_combination hr

theorem publicBatchWrapper86_f10537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 59) = a (.wire 61 71) * a (.virt 12273) := by
  have c34005 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34006 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34007 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_14
  simp only [← c34005, ← c34006, ← c34007] at e_544_14
  have hr := e_544_14
  linear_combination hr

theorem publicBatchWrapper86_f10538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 63) = a (.wire 61 71) * a (.virt 12274) := by
  have c34008 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34009 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34010 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_15
  simp only [← c34008, ← c34009, ← c34010] at e_544_15
  have hr := e_544_15
  linear_combination hr

theorem publicBatchWrapper86_f10539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 67) = a (.wire 61 71) * a (.virt 12276) := by
  have c34011 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34012 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34013 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_16
  simp only [← c34011, ← c34012, ← c34013] at e_544_16
  have hr := e_544_16
  linear_combination hr

theorem publicBatchWrapper86_f10540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 71) = a (.wire 61 71) * a (.virt 12277) := by
  have c34014 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34015 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34016 := (publicBatchWrapper86_copies1063 a h).1
  have e_544_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_17
  simp only [← c34014, ← c34015, ← c34016] at e_544_17
  have hr := e_544_17
  linear_combination hr

theorem publicBatchWrapper86_f10541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 75) = a (.wire 61 71) * a (.virt 12278) := by
  have c34017 := (publicBatchWrapper86_copies1063 a h).2.1
  have c34018 := (publicBatchWrapper86_copies1063 a h).2.2.1
  have c34019 := (publicBatchWrapper86_copies1063 a h).2.2.2.1
  have e_544_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_18
  simp only [← c34017, ← c34018, ← c34019] at e_544_18
  have hr := e_544_18
  linear_combination hr

theorem publicBatchWrapper86_f10542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 79) = a (.wire 61 71) * a (.virt 12279) := by
  have c34020 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.1
  have c34021 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.1
  have c34022 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.1
  have e_544_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_19
  simp only [← c34020, ← c34021, ← c34022] at e_544_19
  have hr := e_544_19
  linear_combination hr

theorem publicBatchWrapper86_f10543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 3) = a (.wire 61 71) * a (.virt 12281) := by
  have c34023 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.1
  have c34024 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.1
  have c34025 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.1
  have e_545_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_0
  simp only [← c34023, ← c34024, ← c34025] at e_545_0
  have hr := e_545_0
  linear_combination hr

theorem publicBatchWrapper86_f10544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 7) = a (.wire 61 71) * a (.virt 12282) := by
  have c34026 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34027 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34028 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_1
  simp only [← c34026, ← c34027, ← c34028] at e_545_1
  have hr := e_545_1
  linear_combination hr

theorem publicBatchWrapper86_f10545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 11) = a (.wire 61 71) * a (.virt 12283) := by
  have c34029 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34030 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34031 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_2
  simp only [← c34029, ← c34030, ← c34031] at e_545_2
  have hr := e_545_2
  linear_combination hr

theorem publicBatchWrapper86_f10546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 15) = a (.wire 61 71) * a (.virt 12284) := by
  have c34032 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34033 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34034 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_3
  simp only [← c34032, ← c34033, ← c34034] at e_545_3
  have hr := e_545_3
  linear_combination hr

theorem publicBatchWrapper86_f10547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 19) = a (.wire 61 71) * a (.virt 12286) := by
  have c34035 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34036 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34037 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_4
  simp only [← c34035, ← c34036, ← c34037] at e_545_4
  have hr := e_545_4
  linear_combination hr

theorem publicBatchWrapper86_f10548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 23) = a (.wire 61 71) * a (.virt 12287) := by
  have c34038 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34039 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34040 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_5
  simp only [← c34038, ← c34039, ← c34040] at e_545_5
  have hr := e_545_5
  linear_combination hr

theorem publicBatchWrapper86_f10549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 27) = a (.wire 61 71) * a (.virt 12288) := by
  have c34041 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34042 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34043 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_6
  simp only [← c34041, ← c34042, ← c34043] at e_545_6
  have hr := e_545_6
  linear_combination hr

theorem publicBatchWrapper86_f10550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 31) = a (.wire 61 71) * a (.virt 12289) := by
  have c34044 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34045 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34046 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_7
  simp only [← c34044, ← c34045, ← c34046] at e_545_7
  have hr := e_545_7
  linear_combination hr

theorem publicBatchWrapper86_f10551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 35) = a (.wire 61 71) * a (.virt 12291) := by
  have c34047 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34048 := (publicBatchWrapper86_copies1064 a h).1
  have c34049 := (publicBatchWrapper86_copies1064 a h).2.1
  have e_545_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_8
  simp only [← c34047, ← c34048, ← c34049] at e_545_8
  have hr := e_545_8
  linear_combination hr

theorem publicBatchWrapper86_f10552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 39) = a (.wire 61 71) * a (.virt 12292) := by
  have c34050 := (publicBatchWrapper86_copies1064 a h).2.2.1
  have c34051 := (publicBatchWrapper86_copies1064 a h).2.2.2.1
  have c34052 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.1
  have e_545_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_9
  simp only [← c34050, ← c34051, ← c34052] at e_545_9
  have hr := e_545_9
  linear_combination hr

theorem publicBatchWrapper86_f10553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 43) = a (.wire 61 71) * a (.virt 12293) := by
  have c34053 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.1
  have c34054 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.1
  have c34055 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.1
  have e_545_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_10
  simp only [← c34053, ← c34054, ← c34055] at e_545_10
  have hr := e_545_10
  linear_combination hr

theorem publicBatchWrapper86_f10554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 47) = a (.wire 61 71) * a (.virt 12294) := by
  have c34056 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.1
  have c34057 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.1
  have c34058 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_545_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_11
  simp only [← c34056, ← c34057, ← c34058] at e_545_11
  have hr := e_545_11
  linear_combination hr

theorem publicBatchWrapper86_f10555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 51) = a (.wire 61 71) * a (.virt 12296) := by
  have c34059 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34060 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34061 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_12
  simp only [← c34059, ← c34060, ← c34061] at e_545_12
  have hr := e_545_12
  linear_combination hr

theorem publicBatchWrapper86_f10556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 55) = a (.wire 61 71) * a (.virt 12297) := by
  have c34062 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34063 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34064 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_13
  simp only [← c34062, ← c34063, ← c34064] at e_545_13
  have hr := e_545_13
  linear_combination hr

theorem publicBatchWrapper86_f10557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 59) = a (.wire 61 71) * a (.virt 12298) := by
  have c34065 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34066 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34067 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_14
  simp only [← c34065, ← c34066, ← c34067] at e_545_14
  have hr := e_545_14
  linear_combination hr

theorem publicBatchWrapper86_f10558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 63) = a (.wire 61 71) * a (.virt 12299) := by
  have c34068 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34069 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34070 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_15
  simp only [← c34068, ← c34069, ← c34070] at e_545_15
  have hr := e_545_15
  linear_combination hr

theorem publicBatchWrapper86_f10559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 67) = a (.wire 61 71) * a (.virt 12301) := by
  have c34071 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34072 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34073 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_16
  simp only [← c34071, ← c34072, ← c34073] at e_545_16
  have hr := e_545_16
  linear_combination hr

theorem publicBatchWrapper86_f10560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 71) = a (.wire 61 71) * a (.virt 12302) := by
  have c34074 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34075 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34076 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_17
  simp only [← c34074, ← c34075, ← c34076] at e_545_17
  have hr := e_545_17
  linear_combination hr

theorem publicBatchWrapper86_f10561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 75) = a (.wire 61 71) * a (.virt 12303) := by
  have c34077 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34078 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34079 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_545_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_18
  simp only [← c34077, ← c34078, ← c34079] at e_545_18
  have hr := e_545_18
  linear_combination hr

theorem publicBatchWrapper86_f10562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 79) = a (.wire 61 71) * a (.virt 12304) := by
  have c34080 := (publicBatchWrapper86_copies1065 a h).1
  have c34081 := (publicBatchWrapper86_copies1065 a h).2.1
  have c34082 := (publicBatchWrapper86_copies1065 a h).2.2.1
  have e_545_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_19
  simp only [← c34080, ← c34081, ← c34082] at e_545_19
  have hr := e_545_19
  linear_combination hr

theorem publicBatchWrapper86_f10563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 3) = a (.wire 61 71) * a (.virt 12306) := by
  have c34083 := (publicBatchWrapper86_copies1065 a h).2.2.2.1
  have c34084 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.1
  have c34085 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.1
  have e_546_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_0
  simp only [← c34083, ← c34084, ← c34085] at e_546_0
  have hr := e_546_0
  linear_combination hr

theorem publicBatchWrapper86_f10564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 7) = a (.wire 61 71) * a (.virt 12307) := by
  have c34086 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.1
  have c34087 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.1
  have c34088 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.1
  have e_546_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_1
  simp only [← c34086, ← c34087, ← c34088] at e_546_1
  have hr := e_546_1
  linear_combination hr

theorem publicBatchWrapper86_f10565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 11) = a (.wire 61 71) * a (.virt 12308) := by
  have c34089 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.1
  have c34090 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34091 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_2
  simp only [← c34089, ← c34090, ← c34091] at e_546_2
  have hr := e_546_2
  linear_combination hr

theorem publicBatchWrapper86_f10566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 15) = a (.wire 61 71) * a (.virt 12309) := by
  have c34092 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34093 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34094 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_3
  simp only [← c34092, ← c34093, ← c34094] at e_546_3
  have hr := e_546_3
  linear_combination hr

theorem publicBatchWrapper86_f10567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 19) = a (.wire 61 71) * a (.virt 12311) := by
  have c34095 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34096 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34097 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_4
  simp only [← c34095, ← c34096, ← c34097] at e_546_4
  have hr := e_546_4
  linear_combination hr

theorem publicBatchWrapper86_f10568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 23) = a (.wire 61 71) * a (.virt 12312) := by
  have c34098 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34099 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34100 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_5
  simp only [← c34098, ← c34099, ← c34100] at e_546_5
  have hr := e_546_5
  linear_combination hr

theorem publicBatchWrapper86_f10569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 27) = a (.wire 61 71) * a (.virt 12313) := by
  have c34101 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34102 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34103 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_6
  simp only [← c34101, ← c34102, ← c34103] at e_546_6
  have hr := e_546_6
  linear_combination hr

theorem publicBatchWrapper86_f10570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 31) = a (.wire 61 71) * a (.virt 12314) := by
  have c34104 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34105 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34106 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_7
  simp only [← c34104, ← c34105, ← c34106] at e_546_7
  have hr := e_546_7
  linear_combination hr

theorem publicBatchWrapper86_f10571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 35) = a (.wire 61 71) * a (.virt 12316) := by
  have c34107 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34108 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34109 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_8
  simp only [← c34107, ← c34108, ← c34109] at e_546_8
  have hr := e_546_8
  linear_combination hr

theorem publicBatchWrapper86_f10572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 39) = a (.wire 61 71) * a (.virt 12317) := by
  have c34110 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34111 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34112 := (publicBatchWrapper86_copies1066 a h).1
  have e_546_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_9
  simp only [← c34110, ← c34111, ← c34112] at e_546_9
  have hr := e_546_9
  linear_combination hr

theorem publicBatchWrapper86_f10573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 43) = a (.wire 61 71) * a (.virt 12318) := by
  have c34113 := (publicBatchWrapper86_copies1066 a h).2.1
  have c34114 := (publicBatchWrapper86_copies1066 a h).2.2.1
  have c34115 := (publicBatchWrapper86_copies1066 a h).2.2.2.1
  have e_546_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_10
  simp only [← c34113, ← c34114, ← c34115] at e_546_10
  have hr := e_546_10
  linear_combination hr

theorem publicBatchWrapper86_f10574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 47) = a (.wire 61 71) * a (.virt 12319) := by
  have c34116 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.1
  have c34117 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.1
  have c34118 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.1
  have e_546_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_11
  simp only [← c34116, ← c34117, ← c34118] at e_546_11
  have hr := e_546_11
  linear_combination hr

theorem publicBatchWrapper86_f10575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 51) = a (.wire 61 71) * a (.virt 12321) := by
  have c34119 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.1
  have c34120 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.1
  have c34121 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.1
  have e_546_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_12
  simp only [← c34119, ← c34120, ← c34121] at e_546_12
  have hr := e_546_12
  linear_combination hr

theorem publicBatchWrapper86_f10576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 55) = a (.wire 61 71) * a (.virt 12322) := by
  have c34122 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34123 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34124 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_13
  simp only [← c34122, ← c34123, ← c34124] at e_546_13
  have hr := e_546_13
  linear_combination hr

theorem publicBatchWrapper86_f10577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 59) = a (.wire 61 71) * a (.virt 12323) := by
  have c34125 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34126 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34127 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_14
  simp only [← c34125, ← c34126, ← c34127] at e_546_14
  have hr := e_546_14
  linear_combination hr

theorem publicBatchWrapper86_f10578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 63) = a (.wire 61 71) * a (.virt 12324) := by
  have c34128 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34129 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34130 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_15
  simp only [← c34128, ← c34129, ← c34130] at e_546_15
  have hr := e_546_15
  linear_combination hr

theorem publicBatchWrapper86_f10579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 67) = a (.wire 61 71) * a (.virt 12326) := by
  have c34131 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34132 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34133 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_16
  simp only [← c34131, ← c34132, ← c34133] at e_546_16
  have hr := e_546_16
  linear_combination hr

theorem publicBatchWrapper86_f10580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 71) = a (.wire 61 71) * a (.virt 12327) := by
  have c34134 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34135 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34136 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_17
  simp only [← c34134, ← c34135, ← c34136] at e_546_17
  have hr := e_546_17
  linear_combination hr

theorem publicBatchWrapper86_f10581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 75) = a (.wire 61 71) * a (.virt 12328) := by
  have c34137 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34138 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34139 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_18
  simp only [← c34137, ← c34138, ← c34139] at e_546_18
  have hr := e_546_18
  linear_combination hr

theorem publicBatchWrapper86_f10582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 79) = a (.wire 61 71) * a (.virt 12329) := by
  have c34140 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34141 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34142 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_19
  simp only [← c34140, ← c34141, ← c34142] at e_546_19
  have hr := e_546_19
  linear_combination hr

theorem publicBatchWrapper86_f10583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 3) = a (.wire 61 71) * a (.virt 12331) := by
  have c34143 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34144 := (publicBatchWrapper86_copies1067 a h).1
  have c34145 := (publicBatchWrapper86_copies1067 a h).2.1
  have e_547_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_0
  simp only [← c34143, ← c34144, ← c34145] at e_547_0
  have hr := e_547_0
  linear_combination hr

theorem publicBatchWrapper86_f10584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 7) = a (.wire 61 71) * a (.virt 12332) := by
  have c34146 := (publicBatchWrapper86_copies1067 a h).2.2.1
  have c34147 := (publicBatchWrapper86_copies1067 a h).2.2.2.1
  have c34148 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.1
  have e_547_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_1
  simp only [← c34146, ← c34147, ← c34148] at e_547_1
  have hr := e_547_1
  linear_combination hr

theorem publicBatchWrapper86_f10585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 11) = a (.wire 61 71) * a (.virt 12333) := by
  have c34149 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.1
  have c34150 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.1
  have c34151 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.1
  have e_547_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_2
  simp only [← c34149, ← c34150, ← c34151] at e_547_2
  have hr := e_547_2
  linear_combination hr

theorem publicBatchWrapper86_f10586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 15) = a (.wire 61 71) * a (.virt 12334) := by
  have c34152 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.1
  have c34153 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.1
  have c34154 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_547_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_3
  simp only [← c34152, ← c34153, ← c34154] at e_547_3
  have hr := e_547_3
  linear_combination hr

theorem publicBatchWrapper86_f10587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 19) = a (.wire 61 71) * a (.virt 12336) := by
  have c34155 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34156 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34157 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_4
  simp only [← c34155, ← c34156, ← c34157] at e_547_4
  have hr := e_547_4
  linear_combination hr

theorem publicBatchWrapper86_f10588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 23) = a (.wire 61 71) * a (.virt 12337) := by
  have c34158 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34159 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34160 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_5
  simp only [← c34158, ← c34159, ← c34160] at e_547_5
  have hr := e_547_5
  linear_combination hr

theorem publicBatchWrapper86_f10589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 27) = a (.wire 61 71) * a (.virt 12338) := by
  have c34161 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34162 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34163 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_6
  simp only [← c34161, ← c34162, ← c34163] at e_547_6
  have hr := e_547_6
  linear_combination hr

theorem publicBatchWrapper86_f10590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 31) = a (.wire 61 71) * a (.virt 12339) := by
  have c34164 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34165 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34166 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_7
  simp only [← c34164, ← c34165, ← c34166] at e_547_7
  have hr := e_547_7
  linear_combination hr

theorem publicBatchWrapper86_f10591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 35) = a (.wire 61 71) * a (.virt 12341) := by
  have c34167 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34168 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34169 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_8
  simp only [← c34167, ← c34168, ← c34169] at e_547_8
  have hr := e_547_8
  linear_combination hr

theorem publicBatchWrapper86_f10592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 39) = a (.wire 61 71) * a (.virt 12342) := by
  have c34170 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34171 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34172 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_9
  simp only [← c34170, ← c34171, ← c34172] at e_547_9
  have hr := e_547_9
  linear_combination hr

theorem publicBatchWrapper86_f10593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 43) = a (.wire 61 71) * a (.virt 12343) := by
  have c34173 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34174 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34175 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_547_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_10
  simp only [← c34173, ← c34174, ← c34175] at e_547_10
  have hr := e_547_10
  linear_combination hr

theorem publicBatchWrapper86_f10594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 47) = a (.wire 61 71) * a (.virt 12344) := by
  have c34176 := (publicBatchWrapper86_copies1068 a h).1
  have c34177 := (publicBatchWrapper86_copies1068 a h).2.1
  have c34178 := (publicBatchWrapper86_copies1068 a h).2.2.1
  have e_547_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_11
  simp only [← c34176, ← c34177, ← c34178] at e_547_11
  have hr := e_547_11
  linear_combination hr

theorem publicBatchWrapper86_f10595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 51) = a (.wire 61 71) * a (.virt 12346) := by
  have c34179 := (publicBatchWrapper86_copies1068 a h).2.2.2.1
  have c34180 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.1
  have c34181 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.1
  have e_547_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_12
  simp only [← c34179, ← c34180, ← c34181] at e_547_12
  have hr := e_547_12
  linear_combination hr

theorem publicBatchWrapper86_f10596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 55) = a (.wire 61 71) * a (.virt 12347) := by
  have c34182 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.1
  have c34183 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.1
  have c34184 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.1
  have e_547_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_13
  simp only [← c34182, ← c34183, ← c34184] at e_547_13
  have hr := e_547_13
  linear_combination hr

theorem publicBatchWrapper86_f10597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 59) = a (.wire 61 71) * a (.virt 12348) := by
  have c34185 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.1
  have c34186 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34187 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_14
  simp only [← c34185, ← c34186, ← c34187] at e_547_14
  have hr := e_547_14
  linear_combination hr

theorem publicBatchWrapper86_f10598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 63) = a (.wire 61 71) * a (.virt 12349) := by
  have c34188 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34189 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34190 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_15
  simp only [← c34188, ← c34189, ← c34190] at e_547_15
  have hr := e_547_15
  linear_combination hr

theorem publicBatchWrapper86_f10599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 67) = a (.wire 61 71) * a (.virt 12351) := by
  have c34191 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34192 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34193 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_16
  simp only [← c34191, ← c34192, ← c34193] at e_547_16
  have hr := e_547_16
  linear_combination hr

theorem publicBatchWrapper86_f10600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 71) = a (.wire 61 71) * a (.virt 12352) := by
  have c34194 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34195 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34196 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_17
  simp only [← c34194, ← c34195, ← c34196] at e_547_17
  have hr := e_547_17
  linear_combination hr

theorem publicBatchWrapper86_f10601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 75) = a (.wire 61 71) * a (.virt 12353) := by
  have c34197 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34198 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34199 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_18
  simp only [← c34197, ← c34198, ← c34199] at e_547_18
  have hr := e_547_18
  linear_combination hr

theorem publicBatchWrapper86_f10602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 79) = a (.wire 61 71) * a (.virt 12354) := by
  have c34200 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34201 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34202 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_19
  simp only [← c34200, ← c34201, ← c34202] at e_547_19
  have hr := e_547_19
  linear_combination hr

theorem publicBatchWrapper86_f10603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 3) = a (.wire 61 71) * a (.virt 12356) := by
  have c34203 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34204 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34205 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_0
  simp only [← c34203, ← c34204, ← c34205] at e_548_0
  have hr := e_548_0
  linear_combination hr

theorem publicBatchWrapper86_f10604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 7) = a (.wire 61 71) * a (.virt 12357) := by
  have c34206 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34207 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34208 := (publicBatchWrapper86_copies1069 a h).1
  have e_548_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_1
  simp only [← c34206, ← c34207, ← c34208] at e_548_1
  have hr := e_548_1
  linear_combination hr

theorem publicBatchWrapper86_f10605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 11) = a (.wire 61 71) * a (.virt 12358) := by
  have c34209 := (publicBatchWrapper86_copies1069 a h).2.1
  have c34210 := (publicBatchWrapper86_copies1069 a h).2.2.1
  have c34211 := (publicBatchWrapper86_copies1069 a h).2.2.2.1
  have e_548_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_2
  simp only [← c34209, ← c34210, ← c34211] at e_548_2
  have hr := e_548_2
  linear_combination hr

theorem publicBatchWrapper86_f10606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 15) = a (.wire 61 71) * a (.virt 12359) := by
  have c34212 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.1
  have c34213 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.1
  have c34214 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.1
  have e_548_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_3
  simp only [← c34212, ← c34213, ← c34214] at e_548_3
  have hr := e_548_3
  linear_combination hr

theorem publicBatchWrapper86_f10607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 19) = a (.wire 61 71) * a (.virt 12361) := by
  have c34215 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.1
  have c34216 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.1
  have c34217 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.1
  have e_548_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_4
  simp only [← c34215, ← c34216, ← c34217] at e_548_4
  have hr := e_548_4
  linear_combination hr

theorem publicBatchWrapper86_f10608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 23) = a (.wire 61 71) * a (.virt 12362) := by
  have c34218 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34219 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34220 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_5
  simp only [← c34218, ← c34219, ← c34220] at e_548_5
  have hr := e_548_5
  linear_combination hr

theorem publicBatchWrapper86_f10609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 27) = a (.wire 61 71) * a (.virt 12363) := by
  have c34221 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34222 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34223 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_6
  simp only [← c34221, ← c34222, ← c34223] at e_548_6
  have hr := e_548_6
  linear_combination hr

theorem publicBatchWrapper86_f10610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 31) = a (.wire 61 71) * a (.virt 12364) := by
  have c34224 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34225 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34226 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_7
  simp only [← c34224, ← c34225, ← c34226] at e_548_7
  have hr := e_548_7
  linear_combination hr

theorem publicBatchWrapper86_f10611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 35) = a (.wire 61 71) * a (.virt 12366) := by
  have c34227 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34228 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34229 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_8
  simp only [← c34227, ← c34228, ← c34229] at e_548_8
  have hr := e_548_8
  linear_combination hr

theorem publicBatchWrapper86_f10612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 39) = a (.wire 61 71) * a (.virt 12367) := by
  have c34230 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34231 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34232 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_9
  simp only [← c34230, ← c34231, ← c34232] at e_548_9
  have hr := e_548_9
  linear_combination hr

theorem publicBatchWrapper86_f10613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 43) = a (.wire 61 71) * a (.virt 12368) := by
  have c34233 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34234 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34235 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_10
  simp only [← c34233, ← c34234, ← c34235] at e_548_10
  have hr := e_548_10
  linear_combination hr

theorem publicBatchWrapper86_f10614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 47) = a (.wire 61 71) * a (.virt 12369) := by
  have c34236 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34237 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34238 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_11
  simp only [← c34236, ← c34237, ← c34238] at e_548_11
  have hr := e_548_11
  linear_combination hr

theorem publicBatchWrapper86_f10615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 51) = a (.wire 63 27) * a (.virt 12411) := by
  have c34239 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34240 := (publicBatchWrapper86_copies1070 a h).1
  have c34241 := (publicBatchWrapper86_copies1070 a h).2.1
  have e_548_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_12
  simp only [← c34239, ← c34240, ← c34241] at e_548_12
  have hr := e_548_12
  linear_combination hr

theorem publicBatchWrapper86_f10616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 55) = a (.wire 63 27) * a (.virt 12412) := by
  have c34242 := (publicBatchWrapper86_copies1070 a h).2.2.1
  have c34243 := (publicBatchWrapper86_copies1070 a h).2.2.2.1
  have c34244 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.1
  have e_548_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_13
  simp only [← c34242, ← c34243, ← c34244] at e_548_13
  have hr := e_548_13
  linear_combination hr

theorem publicBatchWrapper86_f10617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 59) = a (.wire 63 27) * a (.virt 12413) := by
  have c34245 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.1
  have c34246 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.1
  have c34247 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.1
  have e_548_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_14
  simp only [← c34245, ← c34246, ← c34247] at e_548_14
  have hr := e_548_14
  linear_combination hr

theorem publicBatchWrapper86_f10618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 63) = a (.wire 63 27) * a (.virt 12414) := by
  have c34248 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.1
  have c34249 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.1
  have c34250 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_548_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_15
  simp only [← c34248, ← c34249, ← c34250] at e_548_15
  have hr := e_548_15
  linear_combination hr

theorem publicBatchWrapper86_f10619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 67) = a (.wire 63 27) * a (.virt 12416) := by
  have c34251 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34252 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34253 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_16
  simp only [← c34251, ← c34252, ← c34253] at e_548_16
  have hr := e_548_16
  linear_combination hr

theorem publicBatchWrapper86_f10620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 71) = a (.wire 63 27) * a (.virt 12417) := by
  have c34254 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34255 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34256 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_17
  simp only [← c34254, ← c34255, ← c34256] at e_548_17
  have hr := e_548_17
  linear_combination hr

theorem publicBatchWrapper86_f10621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 75) = a (.wire 63 27) * a (.virt 12418) := by
  have c34257 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34258 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34259 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_18
  simp only [← c34257, ← c34258, ← c34259] at e_548_18
  have hr := e_548_18
  linear_combination hr

theorem publicBatchWrapper86_f10622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 79) = a (.wire 63 27) * a (.virt 12419) := by
  have c34260 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34261 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34262 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_19
  simp only [← c34260, ← c34261, ← c34262] at e_548_19
  have hr := e_548_19
  linear_combination hr

theorem publicBatchWrapper86_f10623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 3) = a (.wire 63 27) * a (.virt 12421) := by
  have c34263 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34264 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34265 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_0
  simp only [← c34263, ← c34264, ← c34265] at e_549_0
  have hr := e_549_0
  linear_combination hr

theorem publicBatchWrapper86_f10624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 7) = a (.wire 63 27) * a (.virt 12422) := by
  have c34266 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34267 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34268 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_1
  simp only [← c34266, ← c34267, ← c34268] at e_549_1
  have hr := e_549_1
  linear_combination hr

theorem publicBatchWrapper86_f10625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 11) = a (.wire 63 27) * a (.virt 12423) := by
  have c34269 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34270 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34271 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_549_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_2
  simp only [← c34269, ← c34270, ← c34271] at e_549_2
  have hr := e_549_2
  linear_combination hr

theorem publicBatchWrapper86_f10626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 15) = a (.wire 63 27) * a (.virt 12424) := by
  have c34272 := (publicBatchWrapper86_copies1071 a h).1
  have c34273 := (publicBatchWrapper86_copies1071 a h).2.1
  have c34274 := (publicBatchWrapper86_copies1071 a h).2.2.1
  have e_549_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_3
  simp only [← c34272, ← c34273, ← c34274] at e_549_3
  have hr := e_549_3
  linear_combination hr

theorem publicBatchWrapper86_f10627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 19) = a (.wire 63 27) * a (.virt 12426) := by
  have c34275 := (publicBatchWrapper86_copies1071 a h).2.2.2.1
  have c34276 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.1
  have c34277 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.1
  have e_549_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_4
  simp only [← c34275, ← c34276, ← c34277] at e_549_4
  have hr := e_549_4
  linear_combination hr

theorem publicBatchWrapper86_f10628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 23) = a (.wire 63 27) * a (.virt 12427) := by
  have c34278 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.1
  have c34279 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.1
  have c34280 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.1
  have e_549_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_5
  simp only [← c34278, ← c34279, ← c34280] at e_549_5
  have hr := e_549_5
  linear_combination hr

theorem publicBatchWrapper86_f10629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 27) = a (.wire 63 27) * a (.virt 12428) := by
  have c34281 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.1
  have c34282 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34283 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_6
  simp only [← c34281, ← c34282, ← c34283] at e_549_6
  have hr := e_549_6
  linear_combination hr

theorem publicBatchWrapper86_f10630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 31) = a (.wire 63 27) * a (.virt 12429) := by
  have c34284 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34285 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34286 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_7
  simp only [← c34284, ← c34285, ← c34286] at e_549_7
  have hr := e_549_7
  linear_combination hr

theorem publicBatchWrapper86_f10631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 35) = a (.wire 63 27) * a (.virt 12431) := by
  have c34287 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34288 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34289 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_8
  simp only [← c34287, ← c34288, ← c34289] at e_549_8
  have hr := e_549_8
  linear_combination hr

theorem publicBatchWrapper86_f10632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 39) = a (.wire 63 27) * a (.virt 12432) := by
  have c34290 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34291 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34292 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_9
  simp only [← c34290, ← c34291, ← c34292] at e_549_9
  have hr := e_549_9
  linear_combination hr

theorem publicBatchWrapper86_f10633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 43) = a (.wire 63 27) * a (.virt 12433) := by
  have c34293 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34294 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34295 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_10
  simp only [← c34293, ← c34294, ← c34295] at e_549_10
  have hr := e_549_10
  linear_combination hr

theorem publicBatchWrapper86_f10634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 47) = a (.wire 63 27) * a (.virt 12434) := by
  have c34296 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34297 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34298 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_11
  simp only [← c34296, ← c34297, ← c34298] at e_549_11
  have hr := e_549_11
  linear_combination hr

theorem publicBatchWrapper86_f10635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 51) = a (.wire 63 27) * a (.virt 12436) := by
  have c34299 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34300 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34301 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_12
  simp only [← c34299, ← c34300, ← c34301] at e_549_12
  have hr := e_549_12
  linear_combination hr

theorem publicBatchWrapper86_f10636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 55) = a (.wire 63 27) * a (.virt 12437) := by
  have c34302 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34303 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34304 := (publicBatchWrapper86_copies1072 a h).1
  have e_549_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_13
  simp only [← c34302, ← c34303, ← c34304] at e_549_13
  have hr := e_549_13
  linear_combination hr

theorem publicBatchWrapper86_f10637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 59) = a (.wire 63 27) * a (.virt 12438) := by
  have c34305 := (publicBatchWrapper86_copies1072 a h).2.1
  have c34306 := (publicBatchWrapper86_copies1072 a h).2.2.1
  have c34307 := (publicBatchWrapper86_copies1072 a h).2.2.2.1
  have e_549_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_14
  simp only [← c34305, ← c34306, ← c34307] at e_549_14
  have hr := e_549_14
  linear_combination hr

theorem publicBatchWrapper86_f10638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 63) = a (.wire 63 27) * a (.virt 12439) := by
  have c34308 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.1
  have c34309 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.1
  have c34310 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.1
  have e_549_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_15
  simp only [← c34308, ← c34309, ← c34310] at e_549_15
  have hr := e_549_15
  linear_combination hr

theorem publicBatchWrapper86_f10639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 67) = a (.wire 63 27) * a (.virt 12441) := by
  have c34311 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.1
  have c34312 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.1
  have c34313 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.1
  have e_549_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_16
  simp only [← c34311, ← c34312, ← c34313] at e_549_16
  have hr := e_549_16
  linear_combination hr

theorem publicBatchWrapper86_f10640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 71) = a (.wire 63 27) * a (.virt 12442) := by
  have c34314 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34315 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34316 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_17
  simp only [← c34314, ← c34315, ← c34316] at e_549_17
  have hr := e_549_17
  linear_combination hr

theorem publicBatchWrapper86_f10641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 75) = a (.wire 63 27) * a (.virt 12443) := by
  have c34317 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34318 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34319 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_18
  simp only [← c34317, ← c34318, ← c34319] at e_549_18
  have hr := e_549_18
  linear_combination hr

theorem publicBatchWrapper86_f10642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 79) = a (.wire 63 27) * a (.virt 12444) := by
  have c34320 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34321 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34322 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_19
  simp only [← c34320, ← c34321, ← c34322] at e_549_19
  have hr := e_549_19
  linear_combination hr

theorem publicBatchWrapper86_f10643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 3) = a (.wire 63 27) * a (.virt 12446) := by
  have c34323 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34324 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34325 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_0
  simp only [← c34323, ← c34324, ← c34325] at e_550_0
  have hr := e_550_0
  linear_combination hr

theorem publicBatchWrapper86_f10644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 7) = a (.wire 63 27) * a (.virt 12447) := by
  have c34326 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34327 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34328 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_1
  simp only [← c34326, ← c34327, ← c34328] at e_550_1
  have hr := e_550_1
  linear_combination hr

theorem publicBatchWrapper86_f10645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 11) = a (.wire 63 27) * a (.virt 12448) := by
  have c34329 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34330 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34331 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_2
  simp only [← c34329, ← c34330, ← c34331] at e_550_2
  have hr := e_550_2
  linear_combination hr

theorem publicBatchWrapper86_f10646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 15) = a (.wire 63 27) * a (.virt 12449) := by
  have c34332 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34333 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34334 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_3
  simp only [← c34332, ← c34333, ← c34334] at e_550_3
  have hr := e_550_3
  linear_combination hr

theorem publicBatchWrapper86_f10647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 19) = a (.wire 63 27) * a (.virt 12451) := by
  have c34335 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34336 := (publicBatchWrapper86_copies1073 a h).1
  have c34337 := (publicBatchWrapper86_copies1073 a h).2.1
  have e_550_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_4
  simp only [← c34335, ← c34336, ← c34337] at e_550_4
  have hr := e_550_4
  linear_combination hr

theorem publicBatchWrapper86_f10648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 23) = a (.wire 63 27) * a (.virt 12452) := by
  have c34338 := (publicBatchWrapper86_copies1073 a h).2.2.1
  have c34339 := (publicBatchWrapper86_copies1073 a h).2.2.2.1
  have c34340 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.1
  have e_550_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_5
  simp only [← c34338, ← c34339, ← c34340] at e_550_5
  have hr := e_550_5
  linear_combination hr

theorem publicBatchWrapper86_f10649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 27) = a (.wire 63 27) * a (.virt 12453) := by
  have c34341 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.1
  have c34342 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.1
  have c34343 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.1
  have e_550_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_6
  simp only [← c34341, ← c34342, ← c34343] at e_550_6
  have hr := e_550_6
  linear_combination hr

theorem publicBatchWrapper86_f10650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 31) = a (.wire 63 27) * a (.virt 12454) := by
  have c34344 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.1
  have c34345 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.1
  have c34346 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_550_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_7
  simp only [← c34344, ← c34345, ← c34346] at e_550_7
  have hr := e_550_7
  linear_combination hr

theorem publicBatchWrapper86_f10651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 35) = a (.wire 63 27) * a (.virt 12456) := by
  have c34347 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34348 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34349 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_8
  simp only [← c34347, ← c34348, ← c34349] at e_550_8
  have hr := e_550_8
  linear_combination hr

theorem publicBatchWrapper86_f10652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 39) = a (.wire 63 27) * a (.virt 12457) := by
  have c34350 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34351 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34352 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_9
  simp only [← c34350, ← c34351, ← c34352] at e_550_9
  have hr := e_550_9
  linear_combination hr

theorem publicBatchWrapper86_f10653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 43) = a (.wire 63 27) * a (.virt 12458) := by
  have c34353 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34354 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34355 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_10
  simp only [← c34353, ← c34354, ← c34355] at e_550_10
  have hr := e_550_10
  linear_combination hr

theorem publicBatchWrapper86_f10654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 47) = a (.wire 63 27) * a (.virt 12459) := by
  have c34356 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34357 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34358 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_11
  simp only [← c34356, ← c34357, ← c34358] at e_550_11
  have hr := e_550_11
  linear_combination hr

theorem publicBatchWrapper86_f10655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 51) = a (.wire 63 27) * a (.virt 12461) := by
  have c34359 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34360 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34361 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_12
  simp only [← c34359, ← c34360, ← c34361] at e_550_12
  have hr := e_550_12
  linear_combination hr

theorem publicBatchWrapper86_f10656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 55) = a (.wire 63 27) * a (.virt 12462) := by
  have c34362 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34363 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34364 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_13
  simp only [← c34362, ← c34363, ← c34364] at e_550_13
  have hr := e_550_13
  linear_combination hr

theorem publicBatchWrapper86_f10657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 59) = a (.wire 63 27) * a (.virt 12463) := by
  have c34365 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34366 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34367 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_550_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_14
  simp only [← c34365, ← c34366, ← c34367] at e_550_14
  have hr := e_550_14
  linear_combination hr

theorem publicBatchWrapper86_f10658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 63) = a (.wire 63 27) * a (.virt 12464) := by
  have c34368 := (publicBatchWrapper86_copies1074 a h).1
  have c34369 := (publicBatchWrapper86_copies1074 a h).2.1
  have c34370 := (publicBatchWrapper86_copies1074 a h).2.2.1
  have e_550_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_15
  simp only [← c34368, ← c34369, ← c34370] at e_550_15
  have hr := e_550_15
  linear_combination hr

theorem publicBatchWrapper86_f10659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 67) = a (.wire 63 27) * a (.virt 12466) := by
  have c34371 := (publicBatchWrapper86_copies1074 a h).2.2.2.1
  have c34372 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.1
  have c34373 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.1
  have e_550_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_16
  simp only [← c34371, ← c34372, ← c34373] at e_550_16
  have hr := e_550_16
  linear_combination hr

theorem publicBatchWrapper86_f10660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 71) = a (.wire 63 27) * a (.virt 12467) := by
  have c34374 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.1
  have c34375 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.1
  have c34376 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.1
  have e_550_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_17
  simp only [← c34374, ← c34375, ← c34376] at e_550_17
  have hr := e_550_17
  linear_combination hr

theorem publicBatchWrapper86_f10661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 75) = a (.wire 63 27) * a (.virt 12468) := by
  have c34377 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.1
  have c34378 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34379 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_18
  simp only [← c34377, ← c34378, ← c34379] at e_550_18
  have hr := e_550_18
  linear_combination hr

theorem publicBatchWrapper86_f10662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 79) = a (.wire 63 27) * a (.virt 12469) := by
  have c34380 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34381 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34382 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_19
  simp only [← c34380, ← c34381, ← c34382] at e_550_19
  have hr := e_550_19
  linear_combination hr

theorem publicBatchWrapper86_f10663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 3) = a (.wire 63 27) * a (.virt 12471) := by
  have c34383 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34384 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34385 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_0
  simp only [← c34383, ← c34384, ← c34385] at e_551_0
  have hr := e_551_0
  linear_combination hr

theorem publicBatchWrapper86_f10664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 7) = a (.wire 63 27) * a (.virt 12472) := by
  have c34386 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34387 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34388 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_1
  simp only [← c34386, ← c34387, ← c34388] at e_551_1
  have hr := e_551_1
  linear_combination hr

theorem publicBatchWrapper86_f10665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 11) = a (.wire 63 27) * a (.virt 12473) := by
  have c34389 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34390 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34391 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_2
  simp only [← c34389, ← c34390, ← c34391] at e_551_2
  have hr := e_551_2
  linear_combination hr

theorem publicBatchWrapper86_f10666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 15) = a (.wire 63 27) * a (.virt 12474) := by
  have c34392 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34393 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34394 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_3
  simp only [← c34392, ← c34393, ← c34394] at e_551_3
  have hr := e_551_3
  linear_combination hr

theorem publicBatchWrapper86_f10667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 19) = a (.wire 63 27) * a (.virt 12476) := by
  have c34395 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34396 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34397 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_4
  simp only [← c34395, ← c34396, ← c34397] at e_551_4
  have hr := e_551_4
  linear_combination hr

theorem publicBatchWrapper86_f10668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 23) = a (.wire 63 27) * a (.virt 12477) := by
  have c34398 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34399 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34400 := (publicBatchWrapper86_copies1075 a h).1
  have e_551_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_5
  simp only [← c34398, ← c34399, ← c34400] at e_551_5
  have hr := e_551_5
  linear_combination hr

theorem publicBatchWrapper86_f10669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 27) = a (.wire 63 27) * a (.virt 12478) := by
  have c34401 := (publicBatchWrapper86_copies1075 a h).2.1
  have c34402 := (publicBatchWrapper86_copies1075 a h).2.2.1
  have c34403 := (publicBatchWrapper86_copies1075 a h).2.2.2.1
  have e_551_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_6
  simp only [← c34401, ← c34402, ← c34403] at e_551_6
  have hr := e_551_6
  linear_combination hr

theorem publicBatchWrapper86_f10670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 31) = a (.wire 63 27) * a (.virt 12479) := by
  have c34404 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.1
  have c34405 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.1
  have c34406 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.1
  have e_551_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_7
  simp only [← c34404, ← c34405, ← c34406] at e_551_7
  have hr := e_551_7
  linear_combination hr

theorem publicBatchWrapper86_f10671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 35) = a (.wire 63 27) * a (.virt 12481) := by
  have c34407 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.1
  have c34408 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.1
  have c34409 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.1
  have e_551_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_8
  simp only [← c34407, ← c34408, ← c34409] at e_551_8
  have hr := e_551_8
  linear_combination hr

theorem publicBatchWrapper86_f10672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 39) = a (.wire 63 27) * a (.virt 12482) := by
  have c34410 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34411 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34412 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_9
  simp only [← c34410, ← c34411, ← c34412] at e_551_9
  have hr := e_551_9
  linear_combination hr

theorem publicBatchWrapper86_f10673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 43) = a (.wire 63 27) * a (.virt 12483) := by
  have c34413 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34414 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34415 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_10
  simp only [← c34413, ← c34414, ← c34415] at e_551_10
  have hr := e_551_10
  linear_combination hr

theorem publicBatchWrapper86_f10674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 47) = a (.wire 63 27) * a (.virt 12484) := by
  have c34416 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34417 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34418 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_11
  simp only [← c34416, ← c34417, ← c34418] at e_551_11
  have hr := e_551_11
  linear_combination hr

theorem publicBatchWrapper86_f10675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 51) = a (.wire 63 27) * a (.virt 12486) := by
  have c34419 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34420 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34421 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_12
  simp only [← c34419, ← c34420, ← c34421] at e_551_12
  have hr := e_551_12
  linear_combination hr

theorem publicBatchWrapper86_f10676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 55) = a (.wire 63 27) * a (.virt 12487) := by
  have c34422 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34423 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34424 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_13
  simp only [← c34422, ← c34423, ← c34424] at e_551_13
  have hr := e_551_13
  linear_combination hr

theorem publicBatchWrapper86_f10677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 59) = a (.wire 63 27) * a (.virt 12488) := by
  have c34425 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34426 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34427 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_14
  simp only [← c34425, ← c34426, ← c34427] at e_551_14
  have hr := e_551_14
  linear_combination hr

theorem publicBatchWrapper86_f10678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 63) = a (.wire 63 27) * a (.virt 12489) := by
  have c34428 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34429 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34430 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_15
  simp only [← c34428, ← c34429, ← c34430] at e_551_15
  have hr := e_551_15
  linear_combination hr

theorem publicBatchWrapper86_f10679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 67) = a (.wire 63 27) * a (.virt 12491) := by
  have c34431 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34432 := (publicBatchWrapper86_copies1076 a h).1
  have c34433 := (publicBatchWrapper86_copies1076 a h).2.1
  have e_551_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_16
  simp only [← c34431, ← c34432, ← c34433] at e_551_16
  have hr := e_551_16
  linear_combination hr

theorem publicBatchWrapper86_f10680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 71) = a (.wire 63 27) * a (.virt 12492) := by
  have c34434 := (publicBatchWrapper86_copies1076 a h).2.2.1
  have c34435 := (publicBatchWrapper86_copies1076 a h).2.2.2.1
  have c34436 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.1
  have e_551_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_17
  simp only [← c34434, ← c34435, ← c34436] at e_551_17
  have hr := e_551_17
  linear_combination hr

theorem publicBatchWrapper86_f10681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 75) = a (.wire 63 27) * a (.virt 12493) := by
  have c34437 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.1
  have c34438 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.1
  have c34439 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.1
  have e_551_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_18
  simp only [← c34437, ← c34438, ← c34439] at e_551_18
  have hr := e_551_18
  linear_combination hr

theorem publicBatchWrapper86_f10682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 79) = a (.wire 63 27) * a (.virt 12494) := by
  have c34440 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.1
  have c34441 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.1
  have c34442 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_551_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_19
  simp only [← c34440, ← c34441, ← c34442] at e_551_19
  have hr := e_551_19
  linear_combination hr

theorem publicBatchWrapper86_f10683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 3) = a (.wire 63 27) * a (.virt 12496) := by
  have c34443 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34444 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34445 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_0
  simp only [← c34443, ← c34444, ← c34445] at e_552_0
  have hr := e_552_0
  linear_combination hr

theorem publicBatchWrapper86_f10684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 7) = a (.wire 63 27) * a (.virt 12497) := by
  have c34446 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34447 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34448 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_1
  simp only [← c34446, ← c34447, ← c34448] at e_552_1
  have hr := e_552_1
  linear_combination hr

theorem publicBatchWrapper86_f10685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 11) = a (.wire 63 27) * a (.virt 12498) := by
  have c34449 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34450 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34451 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_2
  simp only [← c34449, ← c34450, ← c34451] at e_552_2
  have hr := e_552_2
  linear_combination hr

theorem publicBatchWrapper86_f10686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 15) = a (.wire 63 27) * a (.virt 12499) := by
  have c34452 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34453 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34454 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_3
  simp only [← c34452, ← c34453, ← c34454] at e_552_3
  have hr := e_552_3
  linear_combination hr

theorem publicBatchWrapper86_f10687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 19) = a (.wire 63 27) * a (.virt 12501) := by
  have c34455 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34456 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34457 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_4
  simp only [← c34455, ← c34456, ← c34457] at e_552_4
  have hr := e_552_4
  linear_combination hr

theorem publicBatchWrapper86_f10688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 23) = a (.wire 63 27) * a (.virt 12502) := by
  have c34458 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34459 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34460 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_5
  simp only [← c34458, ← c34459, ← c34460] at e_552_5
  have hr := e_552_5
  linear_combination hr

theorem publicBatchWrapper86_f10689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 27) = a (.wire 63 27) * a (.virt 12503) := by
  have c34461 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34462 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34463 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_552_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_6
  simp only [← c34461, ← c34462, ← c34463] at e_552_6
  have hr := e_552_6
  linear_combination hr

theorem publicBatchWrapper86_f10690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 31) = a (.wire 63 27) * a (.virt 12504) := by
  have c34464 := (publicBatchWrapper86_copies1077 a h).1
  have c34465 := (publicBatchWrapper86_copies1077 a h).2.1
  have c34466 := (publicBatchWrapper86_copies1077 a h).2.2.1
  have e_552_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_7
  simp only [← c34464, ← c34465, ← c34466] at e_552_7
  have hr := e_552_7
  linear_combination hr

theorem publicBatchWrapper86_f10691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 35) = a (.wire 63 27) * a (.virt 12506) := by
  have c34467 := (publicBatchWrapper86_copies1077 a h).2.2.2.1
  have c34468 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.1
  have c34469 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.1
  have e_552_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_8
  simp only [← c34467, ← c34468, ← c34469] at e_552_8
  have hr := e_552_8
  linear_combination hr

theorem publicBatchWrapper86_f10692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 39) = a (.wire 63 27) * a (.virt 12507) := by
  have c34470 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.1
  have c34471 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.1
  have c34472 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.1
  have e_552_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_9
  simp only [← c34470, ← c34471, ← c34472] at e_552_9
  have hr := e_552_9
  linear_combination hr

theorem publicBatchWrapper86_f10693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 43) = a (.wire 63 27) * a (.virt 12508) := by
  have c34473 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.1
  have c34474 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34475 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_10
  simp only [← c34473, ← c34474, ← c34475] at e_552_10
  have hr := e_552_10
  linear_combination hr

theorem publicBatchWrapper86_f10694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 47) = a (.wire 63 27) * a (.virt 12509) := by
  have c34476 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34477 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34478 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_11
  simp only [← c34476, ← c34477, ← c34478] at e_552_11
  have hr := e_552_11
  linear_combination hr

theorem publicBatchWrapper86_f10695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 51) = a (.wire 63 27) * a (.virt 12511) := by
  have c34479 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34480 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34481 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_12
  simp only [← c34479, ← c34480, ← c34481] at e_552_12
  have hr := e_552_12
  linear_combination hr

theorem publicBatchWrapper86_f10696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 55) = a (.wire 63 27) * a (.virt 12512) := by
  have c34482 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34483 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34484 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_13
  simp only [← c34482, ← c34483, ← c34484] at e_552_13
  have hr := e_552_13
  linear_combination hr

theorem publicBatchWrapper86_f10697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 59) = a (.wire 63 27) * a (.virt 12513) := by
  have c34485 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34486 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34487 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_14
  simp only [← c34485, ← c34486, ← c34487] at e_552_14
  have hr := e_552_14
  linear_combination hr

theorem publicBatchWrapper86_f10698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 63) = a (.wire 63 27) * a (.virt 12514) := by
  have c34488 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34489 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34490 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_15
  simp only [← c34488, ← c34489, ← c34490] at e_552_15
  have hr := e_552_15
  linear_combination hr

theorem publicBatchWrapper86_f10699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 67) = a (.wire 63 27) * a (.virt 12516) := by
  have c34491 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34492 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34493 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_16
  simp only [← c34491, ← c34492, ← c34493] at e_552_16
  have hr := e_552_16
  linear_combination hr

theorem publicBatchWrapper86_f10700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 71) = a (.wire 63 27) * a (.virt 12517) := by
  have c34494 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34495 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34496 := (publicBatchWrapper86_copies1078 a h).1
  have e_552_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_17
  simp only [← c34494, ← c34495, ← c34496] at e_552_17
  have hr := e_552_17
  linear_combination hr

theorem publicBatchWrapper86_f10701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 75) = a (.wire 63 27) * a (.virt 12518) := by
  have c34497 := (publicBatchWrapper86_copies1078 a h).2.1
  have c34498 := (publicBatchWrapper86_copies1078 a h).2.2.1
  have c34499 := (publicBatchWrapper86_copies1078 a h).2.2.2.1
  have e_552_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_18
  simp only [← c34497, ← c34498, ← c34499] at e_552_18
  have hr := e_552_18
  linear_combination hr

theorem publicBatchWrapper86_f10702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 79) = a (.wire 63 27) * a (.virt 12519) := by
  have c34500 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.1
  have c34501 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.1
  have c34502 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.1
  have e_552_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_19
  simp only [← c34500, ← c34501, ← c34502] at e_552_19
  have hr := e_552_19
  linear_combination hr

theorem publicBatchWrapper86_f10703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 3) = a (.wire 63 27) * a (.virt 12521) := by
  have c34503 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.1
  have c34504 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.1
  have c34505 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.1
  have e_553_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_0
  simp only [← c34503, ← c34504, ← c34505] at e_553_0
  have hr := e_553_0
  linear_combination hr

theorem publicBatchWrapper86_f10704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 7) = a (.wire 63 27) * a (.virt 12522) := by
  have c34506 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34507 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34508 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_1
  simp only [← c34506, ← c34507, ← c34508] at e_553_1
  have hr := e_553_1
  linear_combination hr

theorem publicBatchWrapper86_f10705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 11) = a (.wire 63 27) * a (.virt 12523) := by
  have c34509 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34510 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34511 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_2
  simp only [← c34509, ← c34510, ← c34511] at e_553_2
  have hr := e_553_2
  linear_combination hr

theorem publicBatchWrapper86_f10706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 15) = a (.wire 63 27) * a (.virt 12524) := by
  have c34512 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34513 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34514 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_3
  simp only [← c34512, ← c34513, ← c34514] at e_553_3
  have hr := e_553_3
  linear_combination hr

theorem publicBatchWrapper86_f10707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 19) = a (.wire 63 27) * a (.virt 12526) := by
  have c34515 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34516 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34517 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_4
  simp only [← c34515, ← c34516, ← c34517] at e_553_4
  have hr := e_553_4
  linear_combination hr

theorem publicBatchWrapper86_f10708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 23) = a (.wire 63 27) * a (.virt 12527) := by
  have c34518 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34519 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34520 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_5
  simp only [← c34518, ← c34519, ← c34520] at e_553_5
  have hr := e_553_5
  linear_combination hr

theorem publicBatchWrapper86_f10709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 27) = a (.wire 63 27) * a (.virt 12528) := by
  have c34521 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34522 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34523 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_6
  simp only [← c34521, ← c34522, ← c34523] at e_553_6
  have hr := e_553_6
  linear_combination hr

theorem publicBatchWrapper86_f10710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 31) = a (.wire 63 27) * a (.virt 12529) := by
  have c34524 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34525 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34526 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_7
  simp only [← c34524, ← c34525, ← c34526] at e_553_7
  have hr := e_553_7
  linear_combination hr

end Plonky2Spec.Generated
