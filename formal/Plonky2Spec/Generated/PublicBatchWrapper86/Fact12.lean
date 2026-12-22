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

theorem publicBatchWrapper86_f11711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 35) = a (.wire 70 75) * a (.virt 14101) := by
  have c37527 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37528 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37529 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_8
  simp only [← c37527, ← c37528, ← c37529] at e_603_8
  have hr := e_603_8
  linear_combination hr

theorem publicBatchWrapper86_f11712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 39) = a (.wire 70 75) * a (.virt 14102) := by
  have c37530 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37531 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37532 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_9
  simp only [← c37530, ← c37531, ← c37532] at e_603_9
  have hr := e_603_9
  linear_combination hr

theorem publicBatchWrapper86_f11713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 43) = a (.wire 70 75) * a (.virt 14103) := by
  have c37533 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37534 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37535 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_603_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_10
  simp only [← c37533, ← c37534, ← c37535] at e_603_10
  have hr := e_603_10
  linear_combination hr

theorem publicBatchWrapper86_f11714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 47) = a (.wire 70 75) * a (.virt 14104) := by
  have c37536 := (publicBatchWrapper86_copies1173 a h).1
  have c37537 := (publicBatchWrapper86_copies1173 a h).2.1
  have c37538 := (publicBatchWrapper86_copies1173 a h).2.2.1
  have e_603_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_11
  simp only [← c37536, ← c37537, ← c37538] at e_603_11
  have hr := e_603_11
  linear_combination hr

theorem publicBatchWrapper86_f11715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 51) = a (.wire 70 75) * a (.virt 14106) := by
  have c37539 := (publicBatchWrapper86_copies1173 a h).2.2.2.1
  have c37540 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.1
  have c37541 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.1
  have e_603_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_12
  simp only [← c37539, ← c37540, ← c37541] at e_603_12
  have hr := e_603_12
  linear_combination hr

theorem publicBatchWrapper86_f11716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 55) = a (.wire 70 75) * a (.virt 14107) := by
  have c37542 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.1
  have c37543 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.1
  have c37544 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.1
  have e_603_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_13
  simp only [← c37542, ← c37543, ← c37544] at e_603_13
  have hr := e_603_13
  linear_combination hr

theorem publicBatchWrapper86_f11717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 59) = a (.wire 70 75) * a (.virt 14108) := by
  have c37545 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.1
  have c37546 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37547 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_14
  simp only [← c37545, ← c37546, ← c37547] at e_603_14
  have hr := e_603_14
  linear_combination hr

theorem publicBatchWrapper86_f11718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 63) = a (.wire 70 75) * a (.virt 14109) := by
  have c37548 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37549 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37550 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_15
  simp only [← c37548, ← c37549, ← c37550] at e_603_15
  have hr := e_603_15
  linear_combination hr

theorem publicBatchWrapper86_f11719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 67) = a (.wire 70 75) * a (.virt 14111) := by
  have c37551 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37552 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37553 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_16
  simp only [← c37551, ← c37552, ← c37553] at e_603_16
  have hr := e_603_16
  linear_combination hr

theorem publicBatchWrapper86_f11720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 71) = a (.wire 70 75) * a (.virt 14112) := by
  have c37554 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37555 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37556 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_17
  simp only [← c37554, ← c37555, ← c37556] at e_603_17
  have hr := e_603_17
  linear_combination hr

theorem publicBatchWrapper86_f11721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 75) = a (.wire 70 75) * a (.virt 14113) := by
  have c37557 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37558 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37559 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_18
  simp only [← c37557, ← c37558, ← c37559] at e_603_18
  have hr := e_603_18
  linear_combination hr

theorem publicBatchWrapper86_f11722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 79) = a (.wire 70 75) * a (.virt 14114) := by
  have c37560 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37561 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37562 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_19
  simp only [← c37560, ← c37561, ← c37562] at e_603_19
  have hr := e_603_19
  linear_combination hr

theorem publicBatchWrapper86_f11723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 3) = a (.wire 70 75) * a (.virt 14116) := by
  have c37563 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37564 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37565 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_0
  simp only [← c37563, ← c37564, ← c37565] at e_604_0
  have hr := e_604_0
  linear_combination hr

theorem publicBatchWrapper86_f11724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 7) = a (.wire 70 75) * a (.virt 14117) := by
  have c37566 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37567 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37568 := (publicBatchWrapper86_copies1174 a h).1
  have e_604_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_1
  simp only [← c37566, ← c37567, ← c37568] at e_604_1
  have hr := e_604_1
  linear_combination hr

theorem publicBatchWrapper86_f11725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 11) = a (.wire 70 75) * a (.virt 14118) := by
  have c37569 := (publicBatchWrapper86_copies1174 a h).2.1
  have c37570 := (publicBatchWrapper86_copies1174 a h).2.2.1
  have c37571 := (publicBatchWrapper86_copies1174 a h).2.2.2.1
  have e_604_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_2
  simp only [← c37569, ← c37570, ← c37571] at e_604_2
  have hr := e_604_2
  linear_combination hr

theorem publicBatchWrapper86_f11726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 15) = a (.wire 70 75) * a (.virt 14119) := by
  have c37572 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.1
  have c37573 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.1
  have c37574 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.1
  have e_604_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_3
  simp only [← c37572, ← c37573, ← c37574] at e_604_3
  have hr := e_604_3
  linear_combination hr

theorem publicBatchWrapper86_f11727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 19) = a (.wire 70 75) * a (.virt 14121) := by
  have c37575 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.1
  have c37576 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.1
  have c37577 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.1
  have e_604_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_4
  simp only [← c37575, ← c37576, ← c37577] at e_604_4
  have hr := e_604_4
  linear_combination hr

theorem publicBatchWrapper86_f11728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 23) = a (.wire 70 75) * a (.virt 14122) := by
  have c37578 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37579 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37580 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_5
  simp only [← c37578, ← c37579, ← c37580] at e_604_5
  have hr := e_604_5
  linear_combination hr

theorem publicBatchWrapper86_f11729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 27) = a (.wire 70 75) * a (.virt 14123) := by
  have c37581 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37582 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37583 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_6
  simp only [← c37581, ← c37582, ← c37583] at e_604_6
  have hr := e_604_6
  linear_combination hr

theorem publicBatchWrapper86_f11730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 31) = a (.wire 70 75) * a (.virt 14124) := by
  have c37584 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37585 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37586 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_7
  simp only [← c37584, ← c37585, ← c37586] at e_604_7
  have hr := e_604_7
  linear_combination hr

theorem publicBatchWrapper86_f11731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 35) = a (.wire 70 75) * a (.virt 14126) := by
  have c37587 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37588 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37589 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_8
  simp only [← c37587, ← c37588, ← c37589] at e_604_8
  have hr := e_604_8
  linear_combination hr

theorem publicBatchWrapper86_f11732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 39) = a (.wire 70 75) * a (.virt 14127) := by
  have c37590 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37591 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37592 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_9
  simp only [← c37590, ← c37591, ← c37592] at e_604_9
  have hr := e_604_9
  linear_combination hr

theorem publicBatchWrapper86_f11733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 43) = a (.wire 70 75) * a (.virt 14128) := by
  have c37593 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37594 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37595 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_10
  simp only [← c37593, ← c37594, ← c37595] at e_604_10
  have hr := e_604_10
  linear_combination hr

theorem publicBatchWrapper86_f11734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 47) = a (.wire 70 75) * a (.virt 14129) := by
  have c37596 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37597 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37598 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_11
  simp only [← c37596, ← c37597, ← c37598] at e_604_11
  have hr := e_604_11
  linear_combination hr

theorem publicBatchWrapper86_f11735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 51) = a (.wire 70 75) * a (.virt 14131) := by
  have c37599 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37600 := (publicBatchWrapper86_copies1175 a h).1
  have c37601 := (publicBatchWrapper86_copies1175 a h).2.1
  have e_604_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_12
  simp only [← c37599, ← c37600, ← c37601] at e_604_12
  have hr := e_604_12
  linear_combination hr

theorem publicBatchWrapper86_f11736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 55) = a (.wire 70 75) * a (.virt 14132) := by
  have c37602 := (publicBatchWrapper86_copies1175 a h).2.2.1
  have c37603 := (publicBatchWrapper86_copies1175 a h).2.2.2.1
  have c37604 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.1
  have e_604_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_13
  simp only [← c37602, ← c37603, ← c37604] at e_604_13
  have hr := e_604_13
  linear_combination hr

theorem publicBatchWrapper86_f11737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 59) = a (.wire 70 75) * a (.virt 14133) := by
  have c37605 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.1
  have c37606 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.1
  have c37607 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.1
  have e_604_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_14
  simp only [← c37605, ← c37606, ← c37607] at e_604_14
  have hr := e_604_14
  linear_combination hr

theorem publicBatchWrapper86_f11738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 63) = a (.wire 70 75) * a (.virt 14134) := by
  have c37608 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.1
  have c37609 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.1
  have c37610 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_604_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_15
  simp only [← c37608, ← c37609, ← c37610] at e_604_15
  have hr := e_604_15
  linear_combination hr

theorem publicBatchWrapper86_f11739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 67) = a (.wire 70 75) * a (.virt 14136) := by
  have c37611 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37612 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37613 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_16
  simp only [← c37611, ← c37612, ← c37613] at e_604_16
  have hr := e_604_16
  linear_combination hr

theorem publicBatchWrapper86_f11740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 71) = a (.wire 70 75) * a (.virt 14137) := by
  have c37614 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37615 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37616 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_17
  simp only [← c37614, ← c37615, ← c37616] at e_604_17
  have hr := e_604_17
  linear_combination hr

theorem publicBatchWrapper86_f11741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 75) = a (.wire 70 75) * a (.virt 14138) := by
  have c37617 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37618 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37619 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_18
  simp only [← c37617, ← c37618, ← c37619] at e_604_18
  have hr := e_604_18
  linear_combination hr

theorem publicBatchWrapper86_f11742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 79) = a (.wire 70 75) * a (.virt 14139) := by
  have c37620 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37621 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37622 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_19
  simp only [← c37620, ← c37621, ← c37622] at e_604_19
  have hr := e_604_19
  linear_combination hr

theorem publicBatchWrapper86_f11743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 3) = a (.wire 70 75) * a (.virt 14141) := by
  have c37623 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37624 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37625 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_0
  simp only [← c37623, ← c37624, ← c37625] at e_605_0
  have hr := e_605_0
  linear_combination hr

theorem publicBatchWrapper86_f11744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 7) = a (.wire 70 75) * a (.virt 14142) := by
  have c37626 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37627 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37628 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_1
  simp only [← c37626, ← c37627, ← c37628] at e_605_1
  have hr := e_605_1
  linear_combination hr

theorem publicBatchWrapper86_f11745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 11) = a (.wire 70 75) * a (.virt 14143) := by
  have c37629 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37630 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37631 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_605_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_2
  simp only [← c37629, ← c37630, ← c37631] at e_605_2
  have hr := e_605_2
  linear_combination hr

theorem publicBatchWrapper86_f11746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 15) = a (.wire 70 75) * a (.virt 14144) := by
  have c37632 := (publicBatchWrapper86_copies1176 a h).1
  have c37633 := (publicBatchWrapper86_copies1176 a h).2.1
  have c37634 := (publicBatchWrapper86_copies1176 a h).2.2.1
  have e_605_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_3
  simp only [← c37632, ← c37633, ← c37634] at e_605_3
  have hr := e_605_3
  linear_combination hr

theorem publicBatchWrapper86_f11747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 19) = a (.wire 70 75) * a (.virt 14146) := by
  have c37635 := (publicBatchWrapper86_copies1176 a h).2.2.2.1
  have c37636 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.1
  have c37637 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.1
  have e_605_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_4
  simp only [← c37635, ← c37636, ← c37637] at e_605_4
  have hr := e_605_4
  linear_combination hr

theorem publicBatchWrapper86_f11748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 23) = a (.wire 70 75) * a (.virt 14147) := by
  have c37638 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.1
  have c37639 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.1
  have c37640 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.1
  have e_605_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_5
  simp only [← c37638, ← c37639, ← c37640] at e_605_5
  have hr := e_605_5
  linear_combination hr

theorem publicBatchWrapper86_f11749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 27) = a (.wire 70 75) * a (.virt 14148) := by
  have c37641 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.1
  have c37642 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37643 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_6
  simp only [← c37641, ← c37642, ← c37643] at e_605_6
  have hr := e_605_6
  linear_combination hr

theorem publicBatchWrapper86_f11750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 31) = a (.wire 70 75) * a (.virt 14149) := by
  have c37644 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37645 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37646 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_7
  simp only [← c37644, ← c37645, ← c37646] at e_605_7
  have hr := e_605_7
  linear_combination hr

theorem publicBatchWrapper86_f11751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 35) = a (.wire 70 75) * a (.virt 14151) := by
  have c37647 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37648 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37649 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_8
  simp only [← c37647, ← c37648, ← c37649] at e_605_8
  have hr := e_605_8
  linear_combination hr

theorem publicBatchWrapper86_f11752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 39) = a (.wire 70 75) * a (.virt 14152) := by
  have c37650 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37651 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37652 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_9
  simp only [← c37650, ← c37651, ← c37652] at e_605_9
  have hr := e_605_9
  linear_combination hr

theorem publicBatchWrapper86_f11753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 43) = a (.wire 70 75) * a (.virt 14153) := by
  have c37653 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37654 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37655 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_10
  simp only [← c37653, ← c37654, ← c37655] at e_605_10
  have hr := e_605_10
  linear_combination hr

theorem publicBatchWrapper86_f11754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 47) = a (.wire 70 75) * a (.virt 14154) := by
  have c37656 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37657 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37658 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_11
  simp only [← c37656, ← c37657, ← c37658] at e_605_11
  have hr := e_605_11
  linear_combination hr

theorem publicBatchWrapper86_f11755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 51) = a (.wire 70 75) * a (.virt 14156) := by
  have c37659 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37660 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37661 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_12
  simp only [← c37659, ← c37660, ← c37661] at e_605_12
  have hr := e_605_12
  linear_combination hr

theorem publicBatchWrapper86_f11756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 55) = a (.wire 70 75) * a (.virt 14157) := by
  have c37662 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37663 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37664 := (publicBatchWrapper86_copies1177 a h).1
  have e_605_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_13
  simp only [← c37662, ← c37663, ← c37664] at e_605_13
  have hr := e_605_13
  linear_combination hr

theorem publicBatchWrapper86_f11757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 59) = a (.wire 70 75) * a (.virt 14158) := by
  have c37665 := (publicBatchWrapper86_copies1177 a h).2.1
  have c37666 := (publicBatchWrapper86_copies1177 a h).2.2.1
  have c37667 := (publicBatchWrapper86_copies1177 a h).2.2.2.1
  have e_605_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_14
  simp only [← c37665, ← c37666, ← c37667] at e_605_14
  have hr := e_605_14
  linear_combination hr

theorem publicBatchWrapper86_f11758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 63) = a (.wire 70 75) * a (.virt 14159) := by
  have c37668 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.1
  have c37669 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.1
  have c37670 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.1
  have e_605_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_15
  simp only [← c37668, ← c37669, ← c37670] at e_605_15
  have hr := e_605_15
  linear_combination hr

theorem publicBatchWrapper86_f11759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 67) = a (.wire 70 75) * a (.virt 14161) := by
  have c37671 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.1
  have c37672 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.1
  have c37673 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.1
  have e_605_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_16
  simp only [← c37671, ← c37672, ← c37673] at e_605_16
  have hr := e_605_16
  linear_combination hr

theorem publicBatchWrapper86_f11760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 71) = a (.wire 70 75) * a (.virt 14162) := by
  have c37674 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37675 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37676 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_17
  simp only [← c37674, ← c37675, ← c37676] at e_605_17
  have hr := e_605_17
  linear_combination hr

theorem publicBatchWrapper86_f11761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 75) = a (.wire 70 75) * a (.virt 14163) := by
  have c37677 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37678 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37679 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_18
  simp only [← c37677, ← c37678, ← c37679] at e_605_18
  have hr := e_605_18
  linear_combination hr

theorem publicBatchWrapper86_f11762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 79) = a (.wire 70 75) * a (.virt 14164) := by
  have c37680 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37681 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37682 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_19
  simp only [← c37680, ← c37681, ← c37682] at e_605_19
  have hr := e_605_19
  linear_combination hr

theorem publicBatchWrapper86_f11763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 3) = a (.wire 70 75) * a (.virt 14166) := by
  have c37683 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37684 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37685 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_0
  simp only [← c37683, ← c37684, ← c37685] at e_606_0
  have hr := e_606_0
  linear_combination hr

theorem publicBatchWrapper86_f11764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 7) = a (.wire 70 75) * a (.virt 14167) := by
  have c37686 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37687 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37688 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_1
  simp only [← c37686, ← c37687, ← c37688] at e_606_1
  have hr := e_606_1
  linear_combination hr

theorem publicBatchWrapper86_f11765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 11) = a (.wire 70 75) * a (.virt 14168) := by
  have c37689 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37690 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37691 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_2
  simp only [← c37689, ← c37690, ← c37691] at e_606_2
  have hr := e_606_2
  linear_combination hr

theorem publicBatchWrapper86_f11766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 15) = a (.wire 70 75) * a (.virt 14169) := by
  have c37692 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37693 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37694 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_3
  simp only [← c37692, ← c37693, ← c37694] at e_606_3
  have hr := e_606_3
  linear_combination hr

theorem publicBatchWrapper86_f11767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 19) = a (.wire 72 31) * a (.virt 14211) := by
  have c37695 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37696 := (publicBatchWrapper86_copies1178 a h).1
  have c37697 := (publicBatchWrapper86_copies1178 a h).2.1
  have e_606_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_4
  simp only [← c37695, ← c37696, ← c37697] at e_606_4
  have hr := e_606_4
  linear_combination hr

theorem publicBatchWrapper86_f11768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 23) = a (.wire 72 31) * a (.virt 14212) := by
  have c37698 := (publicBatchWrapper86_copies1178 a h).2.2.1
  have c37699 := (publicBatchWrapper86_copies1178 a h).2.2.2.1
  have c37700 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.1
  have e_606_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_5
  simp only [← c37698, ← c37699, ← c37700] at e_606_5
  have hr := e_606_5
  linear_combination hr

theorem publicBatchWrapper86_f11769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 27) = a (.wire 72 31) * a (.virt 14213) := by
  have c37701 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.1
  have c37702 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.1
  have c37703 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.1
  have e_606_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_6
  simp only [← c37701, ← c37702, ← c37703] at e_606_6
  have hr := e_606_6
  linear_combination hr

theorem publicBatchWrapper86_f11770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 31) = a (.wire 72 31) * a (.virt 14214) := by
  have c37704 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.1
  have c37705 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.1
  have c37706 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_606_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_7
  simp only [← c37704, ← c37705, ← c37706] at e_606_7
  have hr := e_606_7
  linear_combination hr

theorem publicBatchWrapper86_f11771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 35) = a (.wire 72 31) * a (.virt 14216) := by
  have c37707 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37708 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37709 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_8
  simp only [← c37707, ← c37708, ← c37709] at e_606_8
  have hr := e_606_8
  linear_combination hr

theorem publicBatchWrapper86_f11772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 39) = a (.wire 72 31) * a (.virt 14217) := by
  have c37710 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37711 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37712 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_9
  simp only [← c37710, ← c37711, ← c37712] at e_606_9
  have hr := e_606_9
  linear_combination hr

theorem publicBatchWrapper86_f11773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 43) = a (.wire 72 31) * a (.virt 14218) := by
  have c37713 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37714 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37715 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_10
  simp only [← c37713, ← c37714, ← c37715] at e_606_10
  have hr := e_606_10
  linear_combination hr

theorem publicBatchWrapper86_f11774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 47) = a (.wire 72 31) * a (.virt 14219) := by
  have c37716 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37717 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37718 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_11
  simp only [← c37716, ← c37717, ← c37718] at e_606_11
  have hr := e_606_11
  linear_combination hr

theorem publicBatchWrapper86_f11775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 51) = a (.wire 72 31) * a (.virt 14221) := by
  have c37719 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37720 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37721 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_12
  simp only [← c37719, ← c37720, ← c37721] at e_606_12
  have hr := e_606_12
  linear_combination hr

theorem publicBatchWrapper86_f11776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 55) = a (.wire 72 31) * a (.virt 14222) := by
  have c37722 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37723 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37724 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_13
  simp only [← c37722, ← c37723, ← c37724] at e_606_13
  have hr := e_606_13
  linear_combination hr

theorem publicBatchWrapper86_f11777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 59) = a (.wire 72 31) * a (.virt 14223) := by
  have c37725 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37726 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37727 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_606_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_14
  simp only [← c37725, ← c37726, ← c37727] at e_606_14
  have hr := e_606_14
  linear_combination hr

theorem publicBatchWrapper86_f11778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 63) = a (.wire 72 31) * a (.virt 14224) := by
  have c37728 := (publicBatchWrapper86_copies1179 a h).1
  have c37729 := (publicBatchWrapper86_copies1179 a h).2.1
  have c37730 := (publicBatchWrapper86_copies1179 a h).2.2.1
  have e_606_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_15
  simp only [← c37728, ← c37729, ← c37730] at e_606_15
  have hr := e_606_15
  linear_combination hr

theorem publicBatchWrapper86_f11779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 67) = a (.wire 72 31) * a (.virt 14226) := by
  have c37731 := (publicBatchWrapper86_copies1179 a h).2.2.2.1
  have c37732 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.1
  have c37733 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.1
  have e_606_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_16
  simp only [← c37731, ← c37732, ← c37733] at e_606_16
  have hr := e_606_16
  linear_combination hr

theorem publicBatchWrapper86_f11780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 71) = a (.wire 72 31) * a (.virt 14227) := by
  have c37734 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.1
  have c37735 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.1
  have c37736 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.1
  have e_606_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_17
  simp only [← c37734, ← c37735, ← c37736] at e_606_17
  have hr := e_606_17
  linear_combination hr

theorem publicBatchWrapper86_f11781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 75) = a (.wire 72 31) * a (.virt 14228) := by
  have c37737 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.1
  have c37738 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37739 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_18
  simp only [← c37737, ← c37738, ← c37739] at e_606_18
  have hr := e_606_18
  linear_combination hr

theorem publicBatchWrapper86_f11782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 79) = a (.wire 72 31) * a (.virt 14229) := by
  have c37740 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37741 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37742 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_19
  simp only [← c37740, ← c37741, ← c37742] at e_606_19
  have hr := e_606_19
  linear_combination hr

theorem publicBatchWrapper86_f11783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 3) = a (.wire 72 31) * a (.virt 14231) := by
  have c37743 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37744 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37745 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_0
  simp only [← c37743, ← c37744, ← c37745] at e_607_0
  have hr := e_607_0
  linear_combination hr

theorem publicBatchWrapper86_f11784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 7) = a (.wire 72 31) * a (.virt 14232) := by
  have c37746 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37747 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37748 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_1
  simp only [← c37746, ← c37747, ← c37748] at e_607_1
  have hr := e_607_1
  linear_combination hr

theorem publicBatchWrapper86_f11785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 11) = a (.wire 72 31) * a (.virt 14233) := by
  have c37749 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37750 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37751 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_2
  simp only [← c37749, ← c37750, ← c37751] at e_607_2
  have hr := e_607_2
  linear_combination hr

theorem publicBatchWrapper86_f11786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 15) = a (.wire 72 31) * a (.virt 14234) := by
  have c37752 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37753 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37754 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_3
  simp only [← c37752, ← c37753, ← c37754] at e_607_3
  have hr := e_607_3
  linear_combination hr

theorem publicBatchWrapper86_f11787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 19) = a (.wire 72 31) * a (.virt 14236) := by
  have c37755 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37756 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37757 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_4
  simp only [← c37755, ← c37756, ← c37757] at e_607_4
  have hr := e_607_4
  linear_combination hr

theorem publicBatchWrapper86_f11788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 23) = a (.wire 72 31) * a (.virt 14237) := by
  have c37758 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37759 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37760 := (publicBatchWrapper86_copies1180 a h).1
  have e_607_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_5
  simp only [← c37758, ← c37759, ← c37760] at e_607_5
  have hr := e_607_5
  linear_combination hr

theorem publicBatchWrapper86_f11789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 27) = a (.wire 72 31) * a (.virt 14238) := by
  have c37761 := (publicBatchWrapper86_copies1180 a h).2.1
  have c37762 := (publicBatchWrapper86_copies1180 a h).2.2.1
  have c37763 := (publicBatchWrapper86_copies1180 a h).2.2.2.1
  have e_607_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_6
  simp only [← c37761, ← c37762, ← c37763] at e_607_6
  have hr := e_607_6
  linear_combination hr

theorem publicBatchWrapper86_f11790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 31) = a (.wire 72 31) * a (.virt 14239) := by
  have c37764 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.1
  have c37765 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.1
  have c37766 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.1
  have e_607_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_7
  simp only [← c37764, ← c37765, ← c37766] at e_607_7
  have hr := e_607_7
  linear_combination hr

theorem publicBatchWrapper86_f11791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 35) = a (.wire 72 31) * a (.virt 14241) := by
  have c37767 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.1
  have c37768 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.1
  have c37769 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.1
  have e_607_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_8
  simp only [← c37767, ← c37768, ← c37769] at e_607_8
  have hr := e_607_8
  linear_combination hr

theorem publicBatchWrapper86_f11792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 39) = a (.wire 72 31) * a (.virt 14242) := by
  have c37770 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37771 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37772 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_9
  simp only [← c37770, ← c37771, ← c37772] at e_607_9
  have hr := e_607_9
  linear_combination hr

theorem publicBatchWrapper86_f11793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 43) = a (.wire 72 31) * a (.virt 14243) := by
  have c37773 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37774 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37775 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_10
  simp only [← c37773, ← c37774, ← c37775] at e_607_10
  have hr := e_607_10
  linear_combination hr

theorem publicBatchWrapper86_f11794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 47) = a (.wire 72 31) * a (.virt 14244) := by
  have c37776 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37777 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37778 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_11
  simp only [← c37776, ← c37777, ← c37778] at e_607_11
  have hr := e_607_11
  linear_combination hr

theorem publicBatchWrapper86_f11795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 51) = a (.wire 72 31) * a (.virt 14246) := by
  have c37779 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37780 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37781 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_12
  simp only [← c37779, ← c37780, ← c37781] at e_607_12
  have hr := e_607_12
  linear_combination hr

theorem publicBatchWrapper86_f11796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 55) = a (.wire 72 31) * a (.virt 14247) := by
  have c37782 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37783 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37784 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_13
  simp only [← c37782, ← c37783, ← c37784] at e_607_13
  have hr := e_607_13
  linear_combination hr

theorem publicBatchWrapper86_f11797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 59) = a (.wire 72 31) * a (.virt 14248) := by
  have c37785 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37786 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37787 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_14
  simp only [← c37785, ← c37786, ← c37787] at e_607_14
  have hr := e_607_14
  linear_combination hr

theorem publicBatchWrapper86_f11798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 63) = a (.wire 72 31) * a (.virt 14249) := by
  have c37788 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37789 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37790 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_15
  simp only [← c37788, ← c37789, ← c37790] at e_607_15
  have hr := e_607_15
  linear_combination hr

theorem publicBatchWrapper86_f11799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 67) = a (.wire 72 31) * a (.virt 14251) := by
  have c37791 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37792 := (publicBatchWrapper86_copies1181 a h).1
  have c37793 := (publicBatchWrapper86_copies1181 a h).2.1
  have e_607_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_16
  simp only [← c37791, ← c37792, ← c37793] at e_607_16
  have hr := e_607_16
  linear_combination hr

theorem publicBatchWrapper86_f11800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 71) = a (.wire 72 31) * a (.virt 14252) := by
  have c37794 := (publicBatchWrapper86_copies1181 a h).2.2.1
  have c37795 := (publicBatchWrapper86_copies1181 a h).2.2.2.1
  have c37796 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.1
  have e_607_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_17
  simp only [← c37794, ← c37795, ← c37796] at e_607_17
  have hr := e_607_17
  linear_combination hr

theorem publicBatchWrapper86_f11801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 75) = a (.wire 72 31) * a (.virt 14253) := by
  have c37797 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.1
  have c37798 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.1
  have c37799 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.1
  have e_607_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_18
  simp only [← c37797, ← c37798, ← c37799] at e_607_18
  have hr := e_607_18
  linear_combination hr

theorem publicBatchWrapper86_f11802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 79) = a (.wire 72 31) * a (.virt 14254) := by
  have c37800 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.1
  have c37801 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.1
  have c37802 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_607_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_19
  simp only [← c37800, ← c37801, ← c37802] at e_607_19
  have hr := e_607_19
  linear_combination hr

theorem publicBatchWrapper86_f11803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 3) = a (.wire 72 31) * a (.virt 14256) := by
  have c37803 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37804 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37805 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_0
  simp only [← c37803, ← c37804, ← c37805] at e_608_0
  have hr := e_608_0
  linear_combination hr

theorem publicBatchWrapper86_f11804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 7) = a (.wire 72 31) * a (.virt 14257) := by
  have c37806 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37807 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37808 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_1
  simp only [← c37806, ← c37807, ← c37808] at e_608_1
  have hr := e_608_1
  linear_combination hr

theorem publicBatchWrapper86_f11805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 11) = a (.wire 72 31) * a (.virt 14258) := by
  have c37809 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37810 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37811 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_2
  simp only [← c37809, ← c37810, ← c37811] at e_608_2
  have hr := e_608_2
  linear_combination hr

theorem publicBatchWrapper86_f11806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 15) = a (.wire 72 31) * a (.virt 14259) := by
  have c37812 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37813 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37814 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_3
  simp only [← c37812, ← c37813, ← c37814] at e_608_3
  have hr := e_608_3
  linear_combination hr

theorem publicBatchWrapper86_f11807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 19) = a (.wire 72 31) * a (.virt 14261) := by
  have c37815 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37816 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37817 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_4
  simp only [← c37815, ← c37816, ← c37817] at e_608_4
  have hr := e_608_4
  linear_combination hr

theorem publicBatchWrapper86_f11808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 23) = a (.wire 72 31) * a (.virt 14262) := by
  have c37818 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37819 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37820 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_5
  simp only [← c37818, ← c37819, ← c37820] at e_608_5
  have hr := e_608_5
  linear_combination hr

theorem publicBatchWrapper86_f11809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 27) = a (.wire 72 31) * a (.virt 14263) := by
  have c37821 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37822 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37823 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_608_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_6
  simp only [← c37821, ← c37822, ← c37823] at e_608_6
  have hr := e_608_6
  linear_combination hr

theorem publicBatchWrapper86_f11810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 31) = a (.wire 72 31) * a (.virt 14264) := by
  have c37824 := (publicBatchWrapper86_copies1182 a h).1
  have c37825 := (publicBatchWrapper86_copies1182 a h).2.1
  have c37826 := (publicBatchWrapper86_copies1182 a h).2.2.1
  have e_608_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_7
  simp only [← c37824, ← c37825, ← c37826] at e_608_7
  have hr := e_608_7
  linear_combination hr

theorem publicBatchWrapper86_f11811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 35) = a (.wire 72 31) * a (.virt 14266) := by
  have c37827 := (publicBatchWrapper86_copies1182 a h).2.2.2.1
  have c37828 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.1
  have c37829 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.1
  have e_608_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_8
  simp only [← c37827, ← c37828, ← c37829] at e_608_8
  have hr := e_608_8
  linear_combination hr

theorem publicBatchWrapper86_f11812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 39) = a (.wire 72 31) * a (.virt 14267) := by
  have c37830 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.1
  have c37831 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.1
  have c37832 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.1
  have e_608_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_9
  simp only [← c37830, ← c37831, ← c37832] at e_608_9
  have hr := e_608_9
  linear_combination hr

theorem publicBatchWrapper86_f11813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 43) = a (.wire 72 31) * a (.virt 14268) := by
  have c37833 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.1
  have c37834 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37835 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_10
  simp only [← c37833, ← c37834, ← c37835] at e_608_10
  have hr := e_608_10
  linear_combination hr

theorem publicBatchWrapper86_f11814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 47) = a (.wire 72 31) * a (.virt 14269) := by
  have c37836 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37837 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37838 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_11
  simp only [← c37836, ← c37837, ← c37838] at e_608_11
  have hr := e_608_11
  linear_combination hr

theorem publicBatchWrapper86_f11815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 51) = a (.wire 72 31) * a (.virt 14271) := by
  have c37839 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37840 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37841 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_12
  simp only [← c37839, ← c37840, ← c37841] at e_608_12
  have hr := e_608_12
  linear_combination hr

theorem publicBatchWrapper86_f11816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 55) = a (.wire 72 31) * a (.virt 14272) := by
  have c37842 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37843 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37844 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_13
  simp only [← c37842, ← c37843, ← c37844] at e_608_13
  have hr := e_608_13
  linear_combination hr

theorem publicBatchWrapper86_f11817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 59) = a (.wire 72 31) * a (.virt 14273) := by
  have c37845 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37846 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37847 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_14
  simp only [← c37845, ← c37846, ← c37847] at e_608_14
  have hr := e_608_14
  linear_combination hr

theorem publicBatchWrapper86_f11818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 63) = a (.wire 72 31) * a (.virt 14274) := by
  have c37848 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37849 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37850 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_15
  simp only [← c37848, ← c37849, ← c37850] at e_608_15
  have hr := e_608_15
  linear_combination hr

theorem publicBatchWrapper86_f11819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 67) = a (.wire 72 31) * a (.virt 14276) := by
  have c37851 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37852 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37853 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_16
  simp only [← c37851, ← c37852, ← c37853] at e_608_16
  have hr := e_608_16
  linear_combination hr

theorem publicBatchWrapper86_f11820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 71) = a (.wire 72 31) * a (.virt 14277) := by
  have c37854 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37855 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37856 := (publicBatchWrapper86_copies1183 a h).1
  have e_608_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_17
  simp only [← c37854, ← c37855, ← c37856] at e_608_17
  have hr := e_608_17
  linear_combination hr

theorem publicBatchWrapper86_f11821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 75) = a (.wire 72 31) * a (.virt 14278) := by
  have c37857 := (publicBatchWrapper86_copies1183 a h).2.1
  have c37858 := (publicBatchWrapper86_copies1183 a h).2.2.1
  have c37859 := (publicBatchWrapper86_copies1183 a h).2.2.2.1
  have e_608_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_18
  simp only [← c37857, ← c37858, ← c37859] at e_608_18
  have hr := e_608_18
  linear_combination hr

theorem publicBatchWrapper86_f11822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 79) = a (.wire 72 31) * a (.virt 14279) := by
  have c37860 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.1
  have c37861 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.1
  have c37862 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.1
  have e_608_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_19
  simp only [← c37860, ← c37861, ← c37862] at e_608_19
  have hr := e_608_19
  linear_combination hr

theorem publicBatchWrapper86_f11823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 3) = a (.wire 72 31) * a (.virt 14281) := by
  have c37863 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.1
  have c37864 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.1
  have c37865 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.1
  have e_609_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_0
  simp only [← c37863, ← c37864, ← c37865] at e_609_0
  have hr := e_609_0
  linear_combination hr

theorem publicBatchWrapper86_f11824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 7) = a (.wire 72 31) * a (.virt 14282) := by
  have c37866 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37867 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37868 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_1
  simp only [← c37866, ← c37867, ← c37868] at e_609_1
  have hr := e_609_1
  linear_combination hr

theorem publicBatchWrapper86_f11825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 11) = a (.wire 72 31) * a (.virt 14283) := by
  have c37869 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37870 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37871 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_2
  simp only [← c37869, ← c37870, ← c37871] at e_609_2
  have hr := e_609_2
  linear_combination hr

theorem publicBatchWrapper86_f11826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 15) = a (.wire 72 31) * a (.virt 14284) := by
  have c37872 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37873 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37874 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_3
  simp only [← c37872, ← c37873, ← c37874] at e_609_3
  have hr := e_609_3
  linear_combination hr

theorem publicBatchWrapper86_f11827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 19) = a (.wire 72 31) * a (.virt 14286) := by
  have c37875 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37876 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37877 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_4
  simp only [← c37875, ← c37876, ← c37877] at e_609_4
  have hr := e_609_4
  linear_combination hr

theorem publicBatchWrapper86_f11828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 23) = a (.wire 72 31) * a (.virt 14287) := by
  have c37878 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37879 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37880 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_5
  simp only [← c37878, ← c37879, ← c37880] at e_609_5
  have hr := e_609_5
  linear_combination hr

theorem publicBatchWrapper86_f11829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 27) = a (.wire 72 31) * a (.virt 14288) := by
  have c37881 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37882 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37883 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_6
  simp only [← c37881, ← c37882, ← c37883] at e_609_6
  have hr := e_609_6
  linear_combination hr

theorem publicBatchWrapper86_f11830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 31) = a (.wire 72 31) * a (.virt 14289) := by
  have c37884 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37885 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37886 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_7
  simp only [← c37884, ← c37885, ← c37886] at e_609_7
  have hr := e_609_7
  linear_combination hr

theorem publicBatchWrapper86_f11831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 35) = a (.wire 72 31) * a (.virt 14291) := by
  have c37887 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37888 := (publicBatchWrapper86_copies1184 a h).1
  have c37889 := (publicBatchWrapper86_copies1184 a h).2.1
  have e_609_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_8
  simp only [← c37887, ← c37888, ← c37889] at e_609_8
  have hr := e_609_8
  linear_combination hr

theorem publicBatchWrapper86_f11832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 39) = a (.wire 72 31) * a (.virt 14292) := by
  have c37890 := (publicBatchWrapper86_copies1184 a h).2.2.1
  have c37891 := (publicBatchWrapper86_copies1184 a h).2.2.2.1
  have c37892 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.1
  have e_609_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_9
  simp only [← c37890, ← c37891, ← c37892] at e_609_9
  have hr := e_609_9
  linear_combination hr

theorem publicBatchWrapper86_f11833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 43) = a (.wire 72 31) * a (.virt 14293) := by
  have c37893 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.1
  have c37894 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.1
  have c37895 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.1
  have e_609_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_10
  simp only [← c37893, ← c37894, ← c37895] at e_609_10
  have hr := e_609_10
  linear_combination hr

theorem publicBatchWrapper86_f11834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 47) = a (.wire 72 31) * a (.virt 14294) := by
  have c37896 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.1
  have c37897 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.1
  have c37898 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_609_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_11
  simp only [← c37896, ← c37897, ← c37898] at e_609_11
  have hr := e_609_11
  linear_combination hr

theorem publicBatchWrapper86_f11835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 51) = a (.wire 72 31) * a (.virt 14296) := by
  have c37899 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37900 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37901 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_12
  simp only [← c37899, ← c37900, ← c37901] at e_609_12
  have hr := e_609_12
  linear_combination hr

theorem publicBatchWrapper86_f11836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 55) = a (.wire 72 31) * a (.virt 14297) := by
  have c37902 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37903 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37904 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_13
  simp only [← c37902, ← c37903, ← c37904] at e_609_13
  have hr := e_609_13
  linear_combination hr

theorem publicBatchWrapper86_f11837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 59) = a (.wire 72 31) * a (.virt 14298) := by
  have c37905 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37906 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37907 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_14
  simp only [← c37905, ← c37906, ← c37907] at e_609_14
  have hr := e_609_14
  linear_combination hr

theorem publicBatchWrapper86_f11838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 63) = a (.wire 72 31) * a (.virt 14299) := by
  have c37908 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37909 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37910 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_15
  simp only [← c37908, ← c37909, ← c37910] at e_609_15
  have hr := e_609_15
  linear_combination hr

theorem publicBatchWrapper86_f11839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 67) = a (.wire 72 31) * a (.virt 14301) := by
  have c37911 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37912 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37913 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_16
  simp only [← c37911, ← c37912, ← c37913] at e_609_16
  have hr := e_609_16
  linear_combination hr

theorem publicBatchWrapper86_f11840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 71) = a (.wire 72 31) * a (.virt 14302) := by
  have c37914 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37915 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37916 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_17
  simp only [← c37914, ← c37915, ← c37916] at e_609_17
  have hr := e_609_17
  linear_combination hr

theorem publicBatchWrapper86_f11841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 75) = a (.wire 72 31) * a (.virt 14303) := by
  have c37917 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37918 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37919 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_609_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_18
  simp only [← c37917, ← c37918, ← c37919] at e_609_18
  have hr := e_609_18
  linear_combination hr

theorem publicBatchWrapper86_f11842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 79) = a (.wire 72 31) * a (.virt 14304) := by
  have c37920 := (publicBatchWrapper86_copies1185 a h).1
  have c37921 := (publicBatchWrapper86_copies1185 a h).2.1
  have c37922 := (publicBatchWrapper86_copies1185 a h).2.2.1
  have e_609_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_19
  simp only [← c37920, ← c37921, ← c37922] at e_609_19
  have hr := e_609_19
  linear_combination hr

theorem publicBatchWrapper86_f11843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 3) = a (.wire 72 31) * a (.virt 14306) := by
  have c37923 := (publicBatchWrapper86_copies1185 a h).2.2.2.1
  have c37924 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.1
  have c37925 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.1
  have e_610_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_0
  simp only [← c37923, ← c37924, ← c37925] at e_610_0
  have hr := e_610_0
  linear_combination hr

theorem publicBatchWrapper86_f11844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 7) = a (.wire 72 31) * a (.virt 14307) := by
  have c37926 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.1
  have c37927 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.1
  have c37928 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.1
  have e_610_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_1
  simp only [← c37926, ← c37927, ← c37928] at e_610_1
  have hr := e_610_1
  linear_combination hr

theorem publicBatchWrapper86_f11845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 11) = a (.wire 72 31) * a (.virt 14308) := by
  have c37929 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.1
  have c37930 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37931 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_2
  simp only [← c37929, ← c37930, ← c37931] at e_610_2
  have hr := e_610_2
  linear_combination hr

theorem publicBatchWrapper86_f11846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 15) = a (.wire 72 31) * a (.virt 14309) := by
  have c37932 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37933 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37934 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_3
  simp only [← c37932, ← c37933, ← c37934] at e_610_3
  have hr := e_610_3
  linear_combination hr

theorem publicBatchWrapper86_f11847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 19) = a (.wire 72 31) * a (.virt 14311) := by
  have c37935 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37936 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37937 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_4
  simp only [← c37935, ← c37936, ← c37937] at e_610_4
  have hr := e_610_4
  linear_combination hr

theorem publicBatchWrapper86_f11848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 23) = a (.wire 72 31) * a (.virt 14312) := by
  have c37938 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37939 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37940 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_5
  simp only [← c37938, ← c37939, ← c37940] at e_610_5
  have hr := e_610_5
  linear_combination hr

theorem publicBatchWrapper86_f11849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 27) = a (.wire 72 31) * a (.virt 14313) := by
  have c37941 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37942 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37943 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_6
  simp only [← c37941, ← c37942, ← c37943] at e_610_6
  have hr := e_610_6
  linear_combination hr

theorem publicBatchWrapper86_f11850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 31) = a (.wire 72 31) * a (.virt 14314) := by
  have c37944 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37945 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37946 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_7
  simp only [← c37944, ← c37945, ← c37946] at e_610_7
  have hr := e_610_7
  linear_combination hr

theorem publicBatchWrapper86_f11851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 35) = a (.wire 72 31) * a (.virt 14316) := by
  have c37947 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37948 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37949 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_8
  simp only [← c37947, ← c37948, ← c37949] at e_610_8
  have hr := e_610_8
  linear_combination hr

theorem publicBatchWrapper86_f11852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 39) = a (.wire 72 31) * a (.virt 14317) := by
  have c37950 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37951 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37952 := (publicBatchWrapper86_copies1186 a h).1
  have e_610_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_9
  simp only [← c37950, ← c37951, ← c37952] at e_610_9
  have hr := e_610_9
  linear_combination hr

theorem publicBatchWrapper86_f11853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 43) = a (.wire 72 31) * a (.virt 14318) := by
  have c37953 := (publicBatchWrapper86_copies1186 a h).2.1
  have c37954 := (publicBatchWrapper86_copies1186 a h).2.2.1
  have c37955 := (publicBatchWrapper86_copies1186 a h).2.2.2.1
  have e_610_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_10
  simp only [← c37953, ← c37954, ← c37955] at e_610_10
  have hr := e_610_10
  linear_combination hr

theorem publicBatchWrapper86_f11854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 47) = a (.wire 72 31) * a (.virt 14319) := by
  have c37956 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.1
  have c37957 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.1
  have c37958 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.1
  have e_610_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_11
  simp only [← c37956, ← c37957, ← c37958] at e_610_11
  have hr := e_610_11
  linear_combination hr

theorem publicBatchWrapper86_f11855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 51) = a (.wire 72 31) * a (.virt 14321) := by
  have c37959 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.1
  have c37960 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.1
  have c37961 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.1
  have e_610_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_12
  simp only [← c37959, ← c37960, ← c37961] at e_610_12
  have hr := e_610_12
  linear_combination hr

theorem publicBatchWrapper86_f11856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 55) = a (.wire 72 31) * a (.virt 14322) := by
  have c37962 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37963 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37964 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_13
  simp only [← c37962, ← c37963, ← c37964] at e_610_13
  have hr := e_610_13
  linear_combination hr

theorem publicBatchWrapper86_f11857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 59) = a (.wire 72 31) * a (.virt 14323) := by
  have c37965 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37966 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37967 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_14
  simp only [← c37965, ← c37966, ← c37967] at e_610_14
  have hr := e_610_14
  linear_combination hr

theorem publicBatchWrapper86_f11858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 63) = a (.wire 72 31) * a (.virt 14324) := by
  have c37968 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37969 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37970 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_15
  simp only [← c37968, ← c37969, ← c37970] at e_610_15
  have hr := e_610_15
  linear_combination hr

theorem publicBatchWrapper86_f11859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 67) = a (.wire 72 31) * a (.virt 14326) := by
  have c37971 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37972 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37973 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_16
  simp only [← c37971, ← c37972, ← c37973] at e_610_16
  have hr := e_610_16
  linear_combination hr

theorem publicBatchWrapper86_f11860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 71) = a (.wire 72 31) * a (.virt 14327) := by
  have c37974 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37975 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37976 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_17
  simp only [← c37974, ← c37975, ← c37976] at e_610_17
  have hr := e_610_17
  linear_combination hr

theorem publicBatchWrapper86_f11861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 75) = a (.wire 72 31) * a (.virt 14328) := by
  have c37977 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37978 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37979 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_18
  simp only [← c37977, ← c37978, ← c37979] at e_610_18
  have hr := e_610_18
  linear_combination hr

theorem publicBatchWrapper86_f11862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 79) = a (.wire 72 31) * a (.virt 14329) := by
  have c37980 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37981 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37982 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_19
  simp only [← c37980, ← c37981, ← c37982] at e_610_19
  have hr := e_610_19
  linear_combination hr

theorem publicBatchWrapper86_f11863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 3) = a (.wire 72 31) * a (.virt 14331) := by
  have c37983 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37984 := (publicBatchWrapper86_copies1187 a h).1
  have c37985 := (publicBatchWrapper86_copies1187 a h).2.1
  have e_611_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_0
  simp only [← c37983, ← c37984, ← c37985] at e_611_0
  have hr := e_611_0
  linear_combination hr

theorem publicBatchWrapper86_f11864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 7) = a (.wire 72 31) * a (.virt 14332) := by
  have c37986 := (publicBatchWrapper86_copies1187 a h).2.2.1
  have c37987 := (publicBatchWrapper86_copies1187 a h).2.2.2.1
  have c37988 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.1
  have e_611_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_1
  simp only [← c37986, ← c37987, ← c37988] at e_611_1
  have hr := e_611_1
  linear_combination hr

theorem publicBatchWrapper86_f11865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 11) = a (.wire 72 31) * a (.virt 14333) := by
  have c37989 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.1
  have c37990 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.1
  have c37991 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.1
  have e_611_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_2
  simp only [← c37989, ← c37990, ← c37991] at e_611_2
  have hr := e_611_2
  linear_combination hr

theorem publicBatchWrapper86_f11866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 15) = a (.wire 72 31) * a (.virt 14334) := by
  have c37992 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.1
  have c37993 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.1
  have c37994 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_611_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_3
  simp only [← c37992, ← c37993, ← c37994] at e_611_3
  have hr := e_611_3
  linear_combination hr

theorem publicBatchWrapper86_f11867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 19) = a (.wire 72 31) * a (.virt 14336) := by
  have c37995 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37996 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37997 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_4
  simp only [← c37995, ← c37996, ← c37997] at e_611_4
  have hr := e_611_4
  linear_combination hr

theorem publicBatchWrapper86_f11868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 23) = a (.wire 72 31) * a (.virt 14337) := by
  have c37998 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37999 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38000 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_5
  simp only [← c37998, ← c37999, ← c38000] at e_611_5
  have hr := e_611_5
  linear_combination hr

theorem publicBatchWrapper86_f11869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 27) = a (.wire 72 31) * a (.virt 14338) := by
  have c38001 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38002 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38003 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_6
  simp only [← c38001, ← c38002, ← c38003] at e_611_6
  have hr := e_611_6
  linear_combination hr

theorem publicBatchWrapper86_f11870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 31) = a (.wire 72 31) * a (.virt 14339) := by
  have c38004 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38005 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38006 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_7
  simp only [← c38004, ← c38005, ← c38006] at e_611_7
  have hr := e_611_7
  linear_combination hr

theorem publicBatchWrapper86_f11871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 35) = a (.wire 72 31) * a (.virt 14341) := by
  have c38007 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38008 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38009 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_8
  simp only [← c38007, ← c38008, ← c38009] at e_611_8
  have hr := e_611_8
  linear_combination hr

theorem publicBatchWrapper86_f11872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 39) = a (.wire 72 31) * a (.virt 14342) := by
  have c38010 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38011 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38012 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_9
  simp only [← c38010, ← c38011, ← c38012] at e_611_9
  have hr := e_611_9
  linear_combination hr

theorem publicBatchWrapper86_f11873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 43) = a (.wire 72 31) * a (.virt 14343) := by
  have c38013 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38014 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38015 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_611_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_10
  simp only [← c38013, ← c38014, ← c38015] at e_611_10
  have hr := e_611_10
  linear_combination hr

theorem publicBatchWrapper86_f11874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 47) = a (.wire 72 31) * a (.virt 14344) := by
  have c38016 := (publicBatchWrapper86_copies1188 a h).1
  have c38017 := (publicBatchWrapper86_copies1188 a h).2.1
  have c38018 := (publicBatchWrapper86_copies1188 a h).2.2.1
  have e_611_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_11
  simp only [← c38016, ← c38017, ← c38018] at e_611_11
  have hr := e_611_11
  linear_combination hr

theorem publicBatchWrapper86_f11875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 51) = a (.wire 72 31) * a (.virt 14346) := by
  have c38019 := (publicBatchWrapper86_copies1188 a h).2.2.2.1
  have c38020 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.1
  have c38021 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.1
  have e_611_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_12
  simp only [← c38019, ← c38020, ← c38021] at e_611_12
  have hr := e_611_12
  linear_combination hr

theorem publicBatchWrapper86_f11876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 55) = a (.wire 72 31) * a (.virt 14347) := by
  have c38022 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.1
  have c38023 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.1
  have c38024 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.1
  have e_611_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_13
  simp only [← c38022, ← c38023, ← c38024] at e_611_13
  have hr := e_611_13
  linear_combination hr

theorem publicBatchWrapper86_f11877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 59) = a (.wire 72 31) * a (.virt 14348) := by
  have c38025 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.1
  have c38026 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38027 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_14
  simp only [← c38025, ← c38026, ← c38027] at e_611_14
  have hr := e_611_14
  linear_combination hr

theorem publicBatchWrapper86_f11878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 63) = a (.wire 72 31) * a (.virt 14349) := by
  have c38028 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38029 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38030 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_15
  simp only [← c38028, ← c38029, ← c38030] at e_611_15
  have hr := e_611_15
  linear_combination hr

theorem publicBatchWrapper86_f11879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 67) = a (.wire 72 31) * a (.virt 14351) := by
  have c38031 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38032 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38033 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_16
  simp only [← c38031, ← c38032, ← c38033] at e_611_16
  have hr := e_611_16
  linear_combination hr

theorem publicBatchWrapper86_f11880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 71) = a (.wire 72 31) * a (.virt 14352) := by
  have c38034 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38035 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38036 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_17
  simp only [← c38034, ← c38035, ← c38036] at e_611_17
  have hr := e_611_17
  linear_combination hr

theorem publicBatchWrapper86_f11881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 75) = a (.wire 72 31) * a (.virt 14353) := by
  have c38037 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38038 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38039 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_18
  simp only [← c38037, ← c38038, ← c38039] at e_611_18
  have hr := e_611_18
  linear_combination hr

theorem publicBatchWrapper86_f11882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 79) = a (.wire 72 31) * a (.virt 14354) := by
  have c38040 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38041 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38042 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_19
  simp only [← c38040, ← c38041, ← c38042] at e_611_19
  have hr := e_611_19
  linear_combination hr

theorem publicBatchWrapper86_f11883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 3) = a (.wire 72 31) * a (.virt 14356) := by
  have c38043 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38044 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38045 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_0
  simp only [← c38043, ← c38044, ← c38045] at e_612_0
  have hr := e_612_0
  linear_combination hr

theorem publicBatchWrapper86_f11884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 7) = a (.wire 72 31) * a (.virt 14357) := by
  have c38046 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38047 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38048 := (publicBatchWrapper86_copies1189 a h).1
  have e_612_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_1
  simp only [← c38046, ← c38047, ← c38048] at e_612_1
  have hr := e_612_1
  linear_combination hr

theorem publicBatchWrapper86_f11885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 11) = a (.wire 72 31) * a (.virt 14358) := by
  have c38049 := (publicBatchWrapper86_copies1189 a h).2.1
  have c38050 := (publicBatchWrapper86_copies1189 a h).2.2.1
  have c38051 := (publicBatchWrapper86_copies1189 a h).2.2.2.1
  have e_612_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_2
  simp only [← c38049, ← c38050, ← c38051] at e_612_2
  have hr := e_612_2
  linear_combination hr

theorem publicBatchWrapper86_f11886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 15) = a (.wire 72 31) * a (.virt 14359) := by
  have c38052 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.1
  have c38053 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.1
  have c38054 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.1
  have e_612_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_3
  simp only [← c38052, ← c38053, ← c38054] at e_612_3
  have hr := e_612_3
  linear_combination hr

theorem publicBatchWrapper86_f11887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 19) = a (.wire 72 31) * a (.virt 14361) := by
  have c38055 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.1
  have c38056 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.1
  have c38057 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.1
  have e_612_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_4
  simp only [← c38055, ← c38056, ← c38057] at e_612_4
  have hr := e_612_4
  linear_combination hr

theorem publicBatchWrapper86_f11888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 23) = a (.wire 72 31) * a (.virt 14362) := by
  have c38058 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38059 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38060 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_5
  simp only [← c38058, ← c38059, ← c38060] at e_612_5
  have hr := e_612_5
  linear_combination hr

theorem publicBatchWrapper86_f11889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 27) = a (.wire 72 31) * a (.virt 14363) := by
  have c38061 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38062 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38063 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_6
  simp only [← c38061, ← c38062, ← c38063] at e_612_6
  have hr := e_612_6
  linear_combination hr

theorem publicBatchWrapper86_f11890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 31) = a (.wire 72 31) * a (.virt 14364) := by
  have c38064 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38065 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38066 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_7
  simp only [← c38064, ← c38065, ← c38066] at e_612_7
  have hr := e_612_7
  linear_combination hr

theorem publicBatchWrapper86_f11891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 35) = a (.wire 72 31) * a (.virt 14366) := by
  have c38067 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38068 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38069 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_8
  simp only [← c38067, ← c38068, ← c38069] at e_612_8
  have hr := e_612_8
  linear_combination hr

theorem publicBatchWrapper86_f11892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 39) = a (.wire 72 31) * a (.virt 14367) := by
  have c38070 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38071 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38072 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_9
  simp only [← c38070, ← c38071, ← c38072] at e_612_9
  have hr := e_612_9
  linear_combination hr

theorem publicBatchWrapper86_f11893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 43) = a (.wire 72 31) * a (.virt 14368) := by
  have c38073 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38074 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38075 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_10
  simp only [← c38073, ← c38074, ← c38075] at e_612_10
  have hr := e_612_10
  linear_combination hr

theorem publicBatchWrapper86_f11894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 47) = a (.wire 72 31) * a (.virt 14369) := by
  have c38076 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38077 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38078 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_11
  simp only [← c38076, ← c38077, ← c38078] at e_612_11
  have hr := e_612_11
  linear_combination hr

theorem publicBatchWrapper86_f11895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 51) = a (.wire 72 67) * a (.virt 14411) := by
  have c38079 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38080 := (publicBatchWrapper86_copies1190 a h).1
  have c38081 := (publicBatchWrapper86_copies1190 a h).2.1
  have e_612_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_12
  simp only [← c38079, ← c38080, ← c38081] at e_612_12
  have hr := e_612_12
  linear_combination hr

theorem publicBatchWrapper86_f11896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 55) = a (.wire 72 67) * a (.virt 14412) := by
  have c38082 := (publicBatchWrapper86_copies1190 a h).2.2.1
  have c38083 := (publicBatchWrapper86_copies1190 a h).2.2.2.1
  have c38084 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.1
  have e_612_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_13
  simp only [← c38082, ← c38083, ← c38084] at e_612_13
  have hr := e_612_13
  linear_combination hr

theorem publicBatchWrapper86_f11897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 59) = a (.wire 72 67) * a (.virt 14413) := by
  have c38085 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.1
  have c38086 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.1
  have c38087 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.1
  have e_612_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_14
  simp only [← c38085, ← c38086, ← c38087] at e_612_14
  have hr := e_612_14
  linear_combination hr

theorem publicBatchWrapper86_f11898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 63) = a (.wire 72 67) * a (.virt 14414) := by
  have c38088 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.1
  have c38089 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.1
  have c38090 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_612_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_15
  simp only [← c38088, ← c38089, ← c38090] at e_612_15
  have hr := e_612_15
  linear_combination hr

theorem publicBatchWrapper86_f11899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 67) = a (.wire 72 67) * a (.virt 14416) := by
  have c38091 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38092 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38093 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_16
  simp only [← c38091, ← c38092, ← c38093] at e_612_16
  have hr := e_612_16
  linear_combination hr

theorem publicBatchWrapper86_f11900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 71) = a (.wire 72 67) * a (.virt 14417) := by
  have c38094 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38095 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38096 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_17
  simp only [← c38094, ← c38095, ← c38096] at e_612_17
  have hr := e_612_17
  linear_combination hr

theorem publicBatchWrapper86_f11901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 75) = a (.wire 72 67) * a (.virt 14418) := by
  have c38097 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38098 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38099 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_18
  simp only [← c38097, ← c38098, ← c38099] at e_612_18
  have hr := e_612_18
  linear_combination hr

theorem publicBatchWrapper86_f11902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 79) = a (.wire 72 67) * a (.virt 14419) := by
  have c38100 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38101 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38102 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_19
  simp only [← c38100, ← c38101, ← c38102] at e_612_19
  have hr := e_612_19
  linear_combination hr

theorem publicBatchWrapper86_f11903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 3) = a (.wire 72 67) * a (.virt 14421) := by
  have c38103 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38104 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38105 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_0
  simp only [← c38103, ← c38104, ← c38105] at e_613_0
  have hr := e_613_0
  linear_combination hr

theorem publicBatchWrapper86_f11904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 7) = a (.wire 72 67) * a (.virt 14422) := by
  have c38106 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38107 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38108 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_1
  simp only [← c38106, ← c38107, ← c38108] at e_613_1
  have hr := e_613_1
  linear_combination hr

theorem publicBatchWrapper86_f11905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 11) = a (.wire 72 67) * a (.virt 14423) := by
  have c38109 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38110 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38111 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_613_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_2
  simp only [← c38109, ← c38110, ← c38111] at e_613_2
  have hr := e_613_2
  linear_combination hr

theorem publicBatchWrapper86_f11906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 15) = a (.wire 72 67) * a (.virt 14424) := by
  have c38112 := (publicBatchWrapper86_copies1191 a h).1
  have c38113 := (publicBatchWrapper86_copies1191 a h).2.1
  have c38114 := (publicBatchWrapper86_copies1191 a h).2.2.1
  have e_613_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_3
  simp only [← c38112, ← c38113, ← c38114] at e_613_3
  have hr := e_613_3
  linear_combination hr

theorem publicBatchWrapper86_f11907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 19) = a (.wire 72 67) * a (.virt 14426) := by
  have c38115 := (publicBatchWrapper86_copies1191 a h).2.2.2.1
  have c38116 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.1
  have c38117 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.1
  have e_613_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_4
  simp only [← c38115, ← c38116, ← c38117] at e_613_4
  have hr := e_613_4
  linear_combination hr

theorem publicBatchWrapper86_f11908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 23) = a (.wire 72 67) * a (.virt 14427) := by
  have c38118 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.1
  have c38119 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.1
  have c38120 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.1
  have e_613_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_5
  simp only [← c38118, ← c38119, ← c38120] at e_613_5
  have hr := e_613_5
  linear_combination hr

theorem publicBatchWrapper86_f11909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 27) = a (.wire 72 67) * a (.virt 14428) := by
  have c38121 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.1
  have c38122 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38123 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_6
  simp only [← c38121, ← c38122, ← c38123] at e_613_6
  have hr := e_613_6
  linear_combination hr

theorem publicBatchWrapper86_f11910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 31) = a (.wire 72 67) * a (.virt 14429) := by
  have c38124 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38125 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38126 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_7
  simp only [← c38124, ← c38125, ← c38126] at e_613_7
  have hr := e_613_7
  linear_combination hr

theorem publicBatchWrapper86_f11911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 35) = a (.wire 72 67) * a (.virt 14431) := by
  have c38127 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38128 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38129 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_8
  simp only [← c38127, ← c38128, ← c38129] at e_613_8
  have hr := e_613_8
  linear_combination hr

theorem publicBatchWrapper86_f11912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 39) = a (.wire 72 67) * a (.virt 14432) := by
  have c38130 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38131 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38132 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_9
  simp only [← c38130, ← c38131, ← c38132] at e_613_9
  have hr := e_613_9
  linear_combination hr

theorem publicBatchWrapper86_f11913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 43) = a (.wire 72 67) * a (.virt 14433) := by
  have c38133 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38134 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38135 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_10
  simp only [← c38133, ← c38134, ← c38135] at e_613_10
  have hr := e_613_10
  linear_combination hr

theorem publicBatchWrapper86_f11914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 47) = a (.wire 72 67) * a (.virt 14434) := by
  have c38136 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38137 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38138 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_11
  simp only [← c38136, ← c38137, ← c38138] at e_613_11
  have hr := e_613_11
  linear_combination hr

theorem publicBatchWrapper86_f11915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 51) = a (.wire 72 67) * a (.virt 14436) := by
  have c38139 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38140 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38141 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_12
  simp only [← c38139, ← c38140, ← c38141] at e_613_12
  have hr := e_613_12
  linear_combination hr

theorem publicBatchWrapper86_f11916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 55) = a (.wire 72 67) * a (.virt 14437) := by
  have c38142 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38143 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38144 := (publicBatchWrapper86_copies1192 a h).1
  have e_613_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_13
  simp only [← c38142, ← c38143, ← c38144] at e_613_13
  have hr := e_613_13
  linear_combination hr

theorem publicBatchWrapper86_f11917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 59) = a (.wire 72 67) * a (.virt 14438) := by
  have c38145 := (publicBatchWrapper86_copies1192 a h).2.1
  have c38146 := (publicBatchWrapper86_copies1192 a h).2.2.1
  have c38147 := (publicBatchWrapper86_copies1192 a h).2.2.2.1
  have e_613_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_14
  simp only [← c38145, ← c38146, ← c38147] at e_613_14
  have hr := e_613_14
  linear_combination hr

theorem publicBatchWrapper86_f11918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 63) = a (.wire 72 67) * a (.virt 14439) := by
  have c38148 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.1
  have c38149 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.1
  have c38150 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.1
  have e_613_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_15
  simp only [← c38148, ← c38149, ← c38150] at e_613_15
  have hr := e_613_15
  linear_combination hr

theorem publicBatchWrapper86_f11919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 67) = a (.wire 72 67) * a (.virt 14441) := by
  have c38151 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.1
  have c38152 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.1
  have c38153 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.1
  have e_613_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_16
  simp only [← c38151, ← c38152, ← c38153] at e_613_16
  have hr := e_613_16
  linear_combination hr

theorem publicBatchWrapper86_f11920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 71) = a (.wire 72 67) * a (.virt 14442) := by
  have c38154 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38155 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38156 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_17
  simp only [← c38154, ← c38155, ← c38156] at e_613_17
  have hr := e_613_17
  linear_combination hr

theorem publicBatchWrapper86_f11921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 75) = a (.wire 72 67) * a (.virt 14443) := by
  have c38157 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38158 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38159 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_18
  simp only [← c38157, ← c38158, ← c38159] at e_613_18
  have hr := e_613_18
  linear_combination hr

theorem publicBatchWrapper86_f11922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 79) = a (.wire 72 67) * a (.virt 14444) := by
  have c38160 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38161 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38162 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_19
  simp only [← c38160, ← c38161, ← c38162] at e_613_19
  have hr := e_613_19
  linear_combination hr

theorem publicBatchWrapper86_f11923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 3) = a (.wire 72 67) * a (.virt 14446) := by
  have c38163 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38164 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38165 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_0
  simp only [← c38163, ← c38164, ← c38165] at e_614_0
  have hr := e_614_0
  linear_combination hr

theorem publicBatchWrapper86_f11924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 7) = a (.wire 72 67) * a (.virt 14447) := by
  have c38166 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38167 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38168 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_1
  simp only [← c38166, ← c38167, ← c38168] at e_614_1
  have hr := e_614_1
  linear_combination hr

theorem publicBatchWrapper86_f11925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 11) = a (.wire 72 67) * a (.virt 14448) := by
  have c38169 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38170 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38171 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_2
  simp only [← c38169, ← c38170, ← c38171] at e_614_2
  have hr := e_614_2
  linear_combination hr

theorem publicBatchWrapper86_f11926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 15) = a (.wire 72 67) * a (.virt 14449) := by
  have c38172 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38173 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38174 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_3
  simp only [← c38172, ← c38173, ← c38174] at e_614_3
  have hr := e_614_3
  linear_combination hr

theorem publicBatchWrapper86_f11927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 19) = a (.wire 72 67) * a (.virt 14451) := by
  have c38175 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38176 := (publicBatchWrapper86_copies1193 a h).1
  have c38177 := (publicBatchWrapper86_copies1193 a h).2.1
  have e_614_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_4
  simp only [← c38175, ← c38176, ← c38177] at e_614_4
  have hr := e_614_4
  linear_combination hr

theorem publicBatchWrapper86_f11928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 23) = a (.wire 72 67) * a (.virt 14452) := by
  have c38178 := (publicBatchWrapper86_copies1193 a h).2.2.1
  have c38179 := (publicBatchWrapper86_copies1193 a h).2.2.2.1
  have c38180 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.1
  have e_614_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_5
  simp only [← c38178, ← c38179, ← c38180] at e_614_5
  have hr := e_614_5
  linear_combination hr

theorem publicBatchWrapper86_f11929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 27) = a (.wire 72 67) * a (.virt 14453) := by
  have c38181 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.1
  have c38182 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.1
  have c38183 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.1
  have e_614_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_6
  simp only [← c38181, ← c38182, ← c38183] at e_614_6
  have hr := e_614_6
  linear_combination hr

theorem publicBatchWrapper86_f11930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 31) = a (.wire 72 67) * a (.virt 14454) := by
  have c38184 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.1
  have c38185 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.1
  have c38186 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_614_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_7
  simp only [← c38184, ← c38185, ← c38186] at e_614_7
  have hr := e_614_7
  linear_combination hr

theorem publicBatchWrapper86_f11931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 35) = a (.wire 72 67) * a (.virt 14456) := by
  have c38187 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38188 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38189 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_8
  simp only [← c38187, ← c38188, ← c38189] at e_614_8
  have hr := e_614_8
  linear_combination hr

theorem publicBatchWrapper86_f11932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 39) = a (.wire 72 67) * a (.virt 14457) := by
  have c38190 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38191 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38192 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_9
  simp only [← c38190, ← c38191, ← c38192] at e_614_9
  have hr := e_614_9
  linear_combination hr

theorem publicBatchWrapper86_f11933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 43) = a (.wire 72 67) * a (.virt 14458) := by
  have c38193 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38194 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38195 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_10
  simp only [← c38193, ← c38194, ← c38195] at e_614_10
  have hr := e_614_10
  linear_combination hr

theorem publicBatchWrapper86_f11934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 47) = a (.wire 72 67) * a (.virt 14459) := by
  have c38196 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38197 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38198 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_11
  simp only [← c38196, ← c38197, ← c38198] at e_614_11
  have hr := e_614_11
  linear_combination hr

theorem publicBatchWrapper86_f11935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 51) = a (.wire 72 67) * a (.virt 14461) := by
  have c38199 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38200 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38201 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_12
  simp only [← c38199, ← c38200, ← c38201] at e_614_12
  have hr := e_614_12
  linear_combination hr

theorem publicBatchWrapper86_f11936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 55) = a (.wire 72 67) * a (.virt 14462) := by
  have c38202 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38203 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38204 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_13
  simp only [← c38202, ← c38203, ← c38204] at e_614_13
  have hr := e_614_13
  linear_combination hr

theorem publicBatchWrapper86_f11937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 59) = a (.wire 72 67) * a (.virt 14463) := by
  have c38205 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38206 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38207 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_614_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_14
  simp only [← c38205, ← c38206, ← c38207] at e_614_14
  have hr := e_614_14
  linear_combination hr

theorem publicBatchWrapper86_f11938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 63) = a (.wire 72 67) * a (.virt 14464) := by
  have c38208 := (publicBatchWrapper86_copies1194 a h).1
  have c38209 := (publicBatchWrapper86_copies1194 a h).2.1
  have c38210 := (publicBatchWrapper86_copies1194 a h).2.2.1
  have e_614_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_15
  simp only [← c38208, ← c38209, ← c38210] at e_614_15
  have hr := e_614_15
  linear_combination hr

theorem publicBatchWrapper86_f11939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 67) = a (.wire 72 67) * a (.virt 14466) := by
  have c38211 := (publicBatchWrapper86_copies1194 a h).2.2.2.1
  have c38212 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.1
  have c38213 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.1
  have e_614_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_16
  simp only [← c38211, ← c38212, ← c38213] at e_614_16
  have hr := e_614_16
  linear_combination hr

theorem publicBatchWrapper86_f11940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 71) = a (.wire 72 67) * a (.virt 14467) := by
  have c38214 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.1
  have c38215 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.1
  have c38216 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.1
  have e_614_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_17
  simp only [← c38214, ← c38215, ← c38216] at e_614_17
  have hr := e_614_17
  linear_combination hr

theorem publicBatchWrapper86_f11941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 75) = a (.wire 72 67) * a (.virt 14468) := by
  have c38217 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.1
  have c38218 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38219 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_18
  simp only [← c38217, ← c38218, ← c38219] at e_614_18
  have hr := e_614_18
  linear_combination hr

theorem publicBatchWrapper86_f11942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 79) = a (.wire 72 67) * a (.virt 14469) := by
  have c38220 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38221 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38222 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_19
  simp only [← c38220, ← c38221, ← c38222] at e_614_19
  have hr := e_614_19
  linear_combination hr

theorem publicBatchWrapper86_f11943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 3) = a (.wire 72 67) * a (.virt 14471) := by
  have c38223 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38224 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38225 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_0
  simp only [← c38223, ← c38224, ← c38225] at e_615_0
  have hr := e_615_0
  linear_combination hr

theorem publicBatchWrapper86_f11944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 7) = a (.wire 72 67) * a (.virt 14472) := by
  have c38226 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38227 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38228 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_1
  simp only [← c38226, ← c38227, ← c38228] at e_615_1
  have hr := e_615_1
  linear_combination hr

theorem publicBatchWrapper86_f11945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 11) = a (.wire 72 67) * a (.virt 14473) := by
  have c38229 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38230 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38231 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_2
  simp only [← c38229, ← c38230, ← c38231] at e_615_2
  have hr := e_615_2
  linear_combination hr

theorem publicBatchWrapper86_f11946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 15) = a (.wire 72 67) * a (.virt 14474) := by
  have c38232 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38233 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38234 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_3
  simp only [← c38232, ← c38233, ← c38234] at e_615_3
  have hr := e_615_3
  linear_combination hr

theorem publicBatchWrapper86_f11947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 19) = a (.wire 72 67) * a (.virt 14476) := by
  have c38235 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38236 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38237 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_4
  simp only [← c38235, ← c38236, ← c38237] at e_615_4
  have hr := e_615_4
  linear_combination hr

theorem publicBatchWrapper86_f11948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 23) = a (.wire 72 67) * a (.virt 14477) := by
  have c38238 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38239 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38240 := (publicBatchWrapper86_copies1195 a h).1
  have e_615_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_5
  simp only [← c38238, ← c38239, ← c38240] at e_615_5
  have hr := e_615_5
  linear_combination hr

theorem publicBatchWrapper86_f11949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 27) = a (.wire 72 67) * a (.virt 14478) := by
  have c38241 := (publicBatchWrapper86_copies1195 a h).2.1
  have c38242 := (publicBatchWrapper86_copies1195 a h).2.2.1
  have c38243 := (publicBatchWrapper86_copies1195 a h).2.2.2.1
  have e_615_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_6
  simp only [← c38241, ← c38242, ← c38243] at e_615_6
  have hr := e_615_6
  linear_combination hr

theorem publicBatchWrapper86_f11950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 31) = a (.wire 72 67) * a (.virt 14479) := by
  have c38244 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.1
  have c38245 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.1
  have c38246 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.1
  have e_615_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_7
  simp only [← c38244, ← c38245, ← c38246] at e_615_7
  have hr := e_615_7
  linear_combination hr

theorem publicBatchWrapper86_f11951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 35) = a (.wire 72 67) * a (.virt 14481) := by
  have c38247 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.1
  have c38248 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.1
  have c38249 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.1
  have e_615_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_8
  simp only [← c38247, ← c38248, ← c38249] at e_615_8
  have hr := e_615_8
  linear_combination hr

theorem publicBatchWrapper86_f11952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 39) = a (.wire 72 67) * a (.virt 14482) := by
  have c38250 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38251 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38252 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_9
  simp only [← c38250, ← c38251, ← c38252] at e_615_9
  have hr := e_615_9
  linear_combination hr

theorem publicBatchWrapper86_f11953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 43) = a (.wire 72 67) * a (.virt 14483) := by
  have c38253 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38254 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38255 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_10
  simp only [← c38253, ← c38254, ← c38255] at e_615_10
  have hr := e_615_10
  linear_combination hr

theorem publicBatchWrapper86_f11954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 47) = a (.wire 72 67) * a (.virt 14484) := by
  have c38256 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38257 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38258 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_11
  simp only [← c38256, ← c38257, ← c38258] at e_615_11
  have hr := e_615_11
  linear_combination hr

theorem publicBatchWrapper86_f11955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 51) = a (.wire 72 67) * a (.virt 14486) := by
  have c38259 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38260 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38261 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_12
  simp only [← c38259, ← c38260, ← c38261] at e_615_12
  have hr := e_615_12
  linear_combination hr

theorem publicBatchWrapper86_f11956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 55) = a (.wire 72 67) * a (.virt 14487) := by
  have c38262 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38263 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38264 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_13
  simp only [← c38262, ← c38263, ← c38264] at e_615_13
  have hr := e_615_13
  linear_combination hr

theorem publicBatchWrapper86_f11957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 59) = a (.wire 72 67) * a (.virt 14488) := by
  have c38265 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38266 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38267 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_14
  simp only [← c38265, ← c38266, ← c38267] at e_615_14
  have hr := e_615_14
  linear_combination hr

theorem publicBatchWrapper86_f11958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 63) = a (.wire 72 67) * a (.virt 14489) := by
  have c38268 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38269 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38270 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_15
  simp only [← c38268, ← c38269, ← c38270] at e_615_15
  have hr := e_615_15
  linear_combination hr

theorem publicBatchWrapper86_f11959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 67) = a (.wire 72 67) * a (.virt 14491) := by
  have c38271 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38272 := (publicBatchWrapper86_copies1196 a h).1
  have c38273 := (publicBatchWrapper86_copies1196 a h).2.1
  have e_615_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_16
  simp only [← c38271, ← c38272, ← c38273] at e_615_16
  have hr := e_615_16
  linear_combination hr

theorem publicBatchWrapper86_f11960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 71) = a (.wire 72 67) * a (.virt 14492) := by
  have c38274 := (publicBatchWrapper86_copies1196 a h).2.2.1
  have c38275 := (publicBatchWrapper86_copies1196 a h).2.2.2.1
  have c38276 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.1
  have e_615_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_17
  simp only [← c38274, ← c38275, ← c38276] at e_615_17
  have hr := e_615_17
  linear_combination hr

theorem publicBatchWrapper86_f11961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 75) = a (.wire 72 67) * a (.virt 14493) := by
  have c38277 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.1
  have c38278 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.1
  have c38279 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.1
  have e_615_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_18
  simp only [← c38277, ← c38278, ← c38279] at e_615_18
  have hr := e_615_18
  linear_combination hr

theorem publicBatchWrapper86_f11962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 79) = a (.wire 72 67) * a (.virt 14494) := by
  have c38280 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.1
  have c38281 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.1
  have c38282 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_615_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_19
  simp only [← c38280, ← c38281, ← c38282] at e_615_19
  have hr := e_615_19
  linear_combination hr

theorem publicBatchWrapper86_f11963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 3) = a (.wire 72 67) * a (.virt 14496) := by
  have c38283 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38284 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38285 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_0
  simp only [← c38283, ← c38284, ← c38285] at e_616_0
  have hr := e_616_0
  linear_combination hr

theorem publicBatchWrapper86_f11964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 7) = a (.wire 72 67) * a (.virt 14497) := by
  have c38286 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38287 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38288 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_1
  simp only [← c38286, ← c38287, ← c38288] at e_616_1
  have hr := e_616_1
  linear_combination hr

theorem publicBatchWrapper86_f11965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 11) = a (.wire 72 67) * a (.virt 14498) := by
  have c38289 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38290 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38291 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_2
  simp only [← c38289, ← c38290, ← c38291] at e_616_2
  have hr := e_616_2
  linear_combination hr

theorem publicBatchWrapper86_f11966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 15) = a (.wire 72 67) * a (.virt 14499) := by
  have c38292 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38293 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38294 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_3
  simp only [← c38292, ← c38293, ← c38294] at e_616_3
  have hr := e_616_3
  linear_combination hr

theorem publicBatchWrapper86_f11967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 19) = a (.wire 72 67) * a (.virt 14501) := by
  have c38295 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38296 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38297 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_4
  simp only [← c38295, ← c38296, ← c38297] at e_616_4
  have hr := e_616_4
  linear_combination hr

theorem publicBatchWrapper86_f11968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 23) = a (.wire 72 67) * a (.virt 14502) := by
  have c38298 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38299 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38300 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_5
  simp only [← c38298, ← c38299, ← c38300] at e_616_5
  have hr := e_616_5
  linear_combination hr

theorem publicBatchWrapper86_f11969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 27) = a (.wire 72 67) * a (.virt 14503) := by
  have c38301 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38302 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38303 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_616_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_6
  simp only [← c38301, ← c38302, ← c38303] at e_616_6
  have hr := e_616_6
  linear_combination hr

theorem publicBatchWrapper86_f11970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 31) = a (.wire 72 67) * a (.virt 14504) := by
  have c38304 := (publicBatchWrapper86_copies1197 a h).1
  have c38305 := (publicBatchWrapper86_copies1197 a h).2.1
  have c38306 := (publicBatchWrapper86_copies1197 a h).2.2.1
  have e_616_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_7
  simp only [← c38304, ← c38305, ← c38306] at e_616_7
  have hr := e_616_7
  linear_combination hr

theorem publicBatchWrapper86_f11971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 35) = a (.wire 72 67) * a (.virt 14506) := by
  have c38307 := (publicBatchWrapper86_copies1197 a h).2.2.2.1
  have c38308 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.1
  have c38309 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.1
  have e_616_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_8
  simp only [← c38307, ← c38308, ← c38309] at e_616_8
  have hr := e_616_8
  linear_combination hr

theorem publicBatchWrapper86_f11972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 39) = a (.wire 72 67) * a (.virt 14507) := by
  have c38310 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.1
  have c38311 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.1
  have c38312 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.1
  have e_616_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_9
  simp only [← c38310, ← c38311, ← c38312] at e_616_9
  have hr := e_616_9
  linear_combination hr

theorem publicBatchWrapper86_f11973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 43) = a (.wire 72 67) * a (.virt 14508) := by
  have c38313 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.1
  have c38314 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38315 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_10
  simp only [← c38313, ← c38314, ← c38315] at e_616_10
  have hr := e_616_10
  linear_combination hr

theorem publicBatchWrapper86_f11974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 47) = a (.wire 72 67) * a (.virt 14509) := by
  have c38316 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38317 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38318 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_11
  simp only [← c38316, ← c38317, ← c38318] at e_616_11
  have hr := e_616_11
  linear_combination hr

theorem publicBatchWrapper86_f11975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 51) = a (.wire 72 67) * a (.virt 14511) := by
  have c38319 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38320 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38321 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_12
  simp only [← c38319, ← c38320, ← c38321] at e_616_12
  have hr := e_616_12
  linear_combination hr

theorem publicBatchWrapper86_f11976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 55) = a (.wire 72 67) * a (.virt 14512) := by
  have c38322 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38323 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38324 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_13
  simp only [← c38322, ← c38323, ← c38324] at e_616_13
  have hr := e_616_13
  linear_combination hr

theorem publicBatchWrapper86_f11977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 59) = a (.wire 72 67) * a (.virt 14513) := by
  have c38325 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38326 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38327 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_14
  simp only [← c38325, ← c38326, ← c38327] at e_616_14
  have hr := e_616_14
  linear_combination hr

theorem publicBatchWrapper86_f11978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 63) = a (.wire 72 67) * a (.virt 14514) := by
  have c38328 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38329 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38330 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_15
  simp only [← c38328, ← c38329, ← c38330] at e_616_15
  have hr := e_616_15
  linear_combination hr

theorem publicBatchWrapper86_f11979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 67) = a (.wire 72 67) * a (.virt 14516) := by
  have c38331 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38332 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38333 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_16
  simp only [← c38331, ← c38332, ← c38333] at e_616_16
  have hr := e_616_16
  linear_combination hr

theorem publicBatchWrapper86_f11980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 71) = a (.wire 72 67) * a (.virt 14517) := by
  have c38334 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38335 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38336 := (publicBatchWrapper86_copies1198 a h).1
  have e_616_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_17
  simp only [← c38334, ← c38335, ← c38336] at e_616_17
  have hr := e_616_17
  linear_combination hr

theorem publicBatchWrapper86_f11981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 75) = a (.wire 72 67) * a (.virt 14518) := by
  have c38337 := (publicBatchWrapper86_copies1198 a h).2.1
  have c38338 := (publicBatchWrapper86_copies1198 a h).2.2.1
  have c38339 := (publicBatchWrapper86_copies1198 a h).2.2.2.1
  have e_616_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_18
  simp only [← c38337, ← c38338, ← c38339] at e_616_18
  have hr := e_616_18
  linear_combination hr

theorem publicBatchWrapper86_f11982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 79) = a (.wire 72 67) * a (.virt 14519) := by
  have c38340 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.1
  have c38341 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.1
  have c38342 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.1
  have e_616_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_19
  simp only [← c38340, ← c38341, ← c38342] at e_616_19
  have hr := e_616_19
  linear_combination hr

theorem publicBatchWrapper86_f11983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 3) = a (.wire 72 67) * a (.virt 14521) := by
  have c38343 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.1
  have c38344 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.1
  have c38345 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.1
  have e_617_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_0
  simp only [← c38343, ← c38344, ← c38345] at e_617_0
  have hr := e_617_0
  linear_combination hr

theorem publicBatchWrapper86_f11984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 7) = a (.wire 72 67) * a (.virt 14522) := by
  have c38346 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38347 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38348 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_1
  simp only [← c38346, ← c38347, ← c38348] at e_617_1
  have hr := e_617_1
  linear_combination hr

theorem publicBatchWrapper86_f11985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 11) = a (.wire 72 67) * a (.virt 14523) := by
  have c38349 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38350 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38351 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_2
  simp only [← c38349, ← c38350, ← c38351] at e_617_2
  have hr := e_617_2
  linear_combination hr

theorem publicBatchWrapper86_f11986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 15) = a (.wire 72 67) * a (.virt 14524) := by
  have c38352 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38353 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38354 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_3
  simp only [← c38352, ← c38353, ← c38354] at e_617_3
  have hr := e_617_3
  linear_combination hr

theorem publicBatchWrapper86_f11987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 19) = a (.wire 72 67) * a (.virt 14526) := by
  have c38355 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38356 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38357 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_4
  simp only [← c38355, ← c38356, ← c38357] at e_617_4
  have hr := e_617_4
  linear_combination hr

theorem publicBatchWrapper86_f11988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 23) = a (.wire 72 67) * a (.virt 14527) := by
  have c38358 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38359 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38360 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_5
  simp only [← c38358, ← c38359, ← c38360] at e_617_5
  have hr := e_617_5
  linear_combination hr

theorem publicBatchWrapper86_f11989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 27) = a (.wire 72 67) * a (.virt 14528) := by
  have c38361 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38362 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38363 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_6
  simp only [← c38361, ← c38362, ← c38363] at e_617_6
  have hr := e_617_6
  linear_combination hr

theorem publicBatchWrapper86_f11990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 31) = a (.wire 72 67) * a (.virt 14529) := by
  have c38364 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38365 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38366 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_7
  simp only [← c38364, ← c38365, ← c38366] at e_617_7
  have hr := e_617_7
  linear_combination hr

theorem publicBatchWrapper86_f11991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 35) = a (.wire 72 67) * a (.virt 14531) := by
  have c38367 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38368 := (publicBatchWrapper86_copies1199 a h).1
  have c38369 := (publicBatchWrapper86_copies1199 a h).2.1
  have e_617_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_8
  simp only [← c38367, ← c38368, ← c38369] at e_617_8
  have hr := e_617_8
  linear_combination hr

theorem publicBatchWrapper86_f11992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 39) = a (.wire 72 67) * a (.virt 14532) := by
  have c38370 := (publicBatchWrapper86_copies1199 a h).2.2.1
  have c38371 := (publicBatchWrapper86_copies1199 a h).2.2.2.1
  have c38372 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.1
  have e_617_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_9
  simp only [← c38370, ← c38371, ← c38372] at e_617_9
  have hr := e_617_9
  linear_combination hr

theorem publicBatchWrapper86_f11993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 43) = a (.wire 72 67) * a (.virt 14533) := by
  have c38373 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.1
  have c38374 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.1
  have c38375 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.1
  have e_617_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_10
  simp only [← c38373, ← c38374, ← c38375] at e_617_10
  have hr := e_617_10
  linear_combination hr

theorem publicBatchWrapper86_f11994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 47) = a (.wire 72 67) * a (.virt 14534) := by
  have c38376 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.1
  have c38377 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.1
  have c38378 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_617_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_11
  simp only [← c38376, ← c38377, ← c38378] at e_617_11
  have hr := e_617_11
  linear_combination hr

theorem publicBatchWrapper86_f11995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 51) = a (.wire 72 67) * a (.virt 14536) := by
  have c38379 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38380 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38381 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_12
  simp only [← c38379, ← c38380, ← c38381] at e_617_12
  have hr := e_617_12
  linear_combination hr

theorem publicBatchWrapper86_f11996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 55) = a (.wire 72 67) * a (.virt 14537) := by
  have c38382 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38383 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38384 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_13
  simp only [← c38382, ← c38383, ← c38384] at e_617_13
  have hr := e_617_13
  linear_combination hr

theorem publicBatchWrapper86_f11997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 59) = a (.wire 72 67) * a (.virt 14538) := by
  have c38385 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38386 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38387 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_14
  simp only [← c38385, ← c38386, ← c38387] at e_617_14
  have hr := e_617_14
  linear_combination hr

theorem publicBatchWrapper86_f11998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 63) = a (.wire 72 67) * a (.virt 14539) := by
  have c38388 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38389 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38390 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_15
  simp only [← c38388, ← c38389, ← c38390] at e_617_15
  have hr := e_617_15
  linear_combination hr

theorem publicBatchWrapper86_f11999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 67) = a (.wire 72 67) * a (.virt 14541) := by
  have c38391 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38392 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38393 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_16
  simp only [← c38391, ← c38392, ← c38393] at e_617_16
  have hr := e_617_16
  linear_combination hr

theorem publicBatchWrapper86_f12000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 71) = a (.wire 72 67) * a (.virt 14542) := by
  have c38394 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38395 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38396 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_17
  simp only [← c38394, ← c38395, ← c38396] at e_617_17
  have hr := e_617_17
  linear_combination hr

theorem publicBatchWrapper86_f12001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 75) = a (.wire 72 67) * a (.virt 14543) := by
  have c38397 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38398 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38399 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_617_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_18
  simp only [← c38397, ← c38398, ← c38399] at e_617_18
  have hr := e_617_18
  linear_combination hr

theorem publicBatchWrapper86_f12002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 79) = a (.wire 72 67) * a (.virt 14544) := by
  have c38400 := (publicBatchWrapper86_copies1200 a h).1
  have c38401 := (publicBatchWrapper86_copies1200 a h).2.1
  have c38402 := (publicBatchWrapper86_copies1200 a h).2.2.1
  have e_617_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_19
  simp only [← c38400, ← c38401, ← c38402] at e_617_19
  have hr := e_617_19
  linear_combination hr

theorem publicBatchWrapper86_f12003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 3) = a (.wire 72 67) * a (.virt 14546) := by
  have c38403 := (publicBatchWrapper86_copies1200 a h).2.2.2.1
  have c38404 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.1
  have c38405 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.1
  have e_618_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_0
  simp only [← c38403, ← c38404, ← c38405] at e_618_0
  have hr := e_618_0
  linear_combination hr

theorem publicBatchWrapper86_f12004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 7) = a (.wire 72 67) * a (.virt 14547) := by
  have c38406 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.1
  have c38407 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.1
  have c38408 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.1
  have e_618_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_1
  simp only [← c38406, ← c38407, ← c38408] at e_618_1
  have hr := e_618_1
  linear_combination hr

theorem publicBatchWrapper86_f12005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 11) = a (.wire 72 67) * a (.virt 14548) := by
  have c38409 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.1
  have c38410 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38411 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_2
  simp only [← c38409, ← c38410, ← c38411] at e_618_2
  have hr := e_618_2
  linear_combination hr

theorem publicBatchWrapper86_f12006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 15) = a (.wire 72 67) * a (.virt 14549) := by
  have c38412 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38413 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38414 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_3
  simp only [← c38412, ← c38413, ← c38414] at e_618_3
  have hr := e_618_3
  linear_combination hr

theorem publicBatchWrapper86_f12007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 19) = a (.wire 72 67) * a (.virt 14551) := by
  have c38415 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38416 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38417 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_4
  simp only [← c38415, ← c38416, ← c38417] at e_618_4
  have hr := e_618_4
  linear_combination hr

theorem publicBatchWrapper86_f12008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 23) = a (.wire 72 67) * a (.virt 14552) := by
  have c38418 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38419 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38420 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_5
  simp only [← c38418, ← c38419, ← c38420] at e_618_5
  have hr := e_618_5
  linear_combination hr

theorem publicBatchWrapper86_f12009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 27) = a (.wire 72 67) * a (.virt 14553) := by
  have c38421 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38422 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38423 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_6
  simp only [← c38421, ← c38422, ← c38423] at e_618_6
  have hr := e_618_6
  linear_combination hr

theorem publicBatchWrapper86_f12010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 31) = a (.wire 72 67) * a (.virt 14554) := by
  have c38424 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38425 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38426 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_7
  simp only [← c38424, ← c38425, ← c38426] at e_618_7
  have hr := e_618_7
  linear_combination hr

theorem publicBatchWrapper86_f12011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 35) = a (.wire 72 67) * a (.virt 14556) := by
  have c38427 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38428 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38429 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_8
  simp only [← c38427, ← c38428, ← c38429] at e_618_8
  have hr := e_618_8
  linear_combination hr

theorem publicBatchWrapper86_f12012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 39) = a (.wire 72 67) * a (.virt 14557) := by
  have c38430 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38431 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38432 := (publicBatchWrapper86_copies1201 a h).1
  have e_618_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_9
  simp only [← c38430, ← c38431, ← c38432] at e_618_9
  have hr := e_618_9
  linear_combination hr

theorem publicBatchWrapper86_f12013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 43) = a (.wire 72 67) * a (.virt 14558) := by
  have c38433 := (publicBatchWrapper86_copies1201 a h).2.1
  have c38434 := (publicBatchWrapper86_copies1201 a h).2.2.1
  have c38435 := (publicBatchWrapper86_copies1201 a h).2.2.2.1
  have e_618_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_10
  simp only [← c38433, ← c38434, ← c38435] at e_618_10
  have hr := e_618_10
  linear_combination hr

theorem publicBatchWrapper86_f12014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 47) = a (.wire 72 67) * a (.virt 14559) := by
  have c38436 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.1
  have c38437 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.1
  have c38438 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.1
  have e_618_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_11
  simp only [← c38436, ← c38437, ← c38438] at e_618_11
  have hr := e_618_11
  linear_combination hr

theorem publicBatchWrapper86_f12015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 51) = a (.wire 72 67) * a (.virt 14561) := by
  have c38439 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.1
  have c38440 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.1
  have c38441 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.1
  have e_618_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_12
  simp only [← c38439, ← c38440, ← c38441] at e_618_12
  have hr := e_618_12
  linear_combination hr

theorem publicBatchWrapper86_f12016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 55) = a (.wire 72 67) * a (.virt 14562) := by
  have c38442 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38443 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38444 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_13
  simp only [← c38442, ← c38443, ← c38444] at e_618_13
  have hr := e_618_13
  linear_combination hr

theorem publicBatchWrapper86_f12017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 59) = a (.wire 72 67) * a (.virt 14563) := by
  have c38445 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38446 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38447 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_14
  simp only [← c38445, ← c38446, ← c38447] at e_618_14
  have hr := e_618_14
  linear_combination hr

theorem publicBatchWrapper86_f12018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 63) = a (.wire 72 67) * a (.virt 14564) := by
  have c38448 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38449 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38450 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_15
  simp only [← c38448, ← c38449, ← c38450] at e_618_15
  have hr := e_618_15
  linear_combination hr

theorem publicBatchWrapper86_f12019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 67) = a (.wire 72 67) * a (.virt 14566) := by
  have c38451 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38452 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38453 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_16
  simp only [← c38451, ← c38452, ← c38453] at e_618_16
  have hr := e_618_16
  linear_combination hr

theorem publicBatchWrapper86_f12020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 71) = a (.wire 72 67) * a (.virt 14567) := by
  have c38454 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38455 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38456 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_17
  simp only [← c38454, ← c38455, ← c38456] at e_618_17
  have hr := e_618_17
  linear_combination hr

theorem publicBatchWrapper86_f12021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 75) = a (.wire 72 67) * a (.virt 14568) := by
  have c38457 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38458 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38459 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_18
  simp only [← c38457, ← c38458, ← c38459] at e_618_18
  have hr := e_618_18
  linear_combination hr

theorem publicBatchWrapper86_f12022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 79) = a (.wire 72 67) * a (.virt 14569) := by
  have c38460 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38461 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38462 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_19
  simp only [← c38460, ← c38461, ← c38462] at e_618_19
  have hr := e_618_19
  linear_combination hr

theorem publicBatchWrapper86_f12023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 3) = a (.wire 75 23) * a (.virt 14611) := by
  have c38463 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38464 := (publicBatchWrapper86_copies1202 a h).1
  have c38465 := (publicBatchWrapper86_copies1202 a h).2.1
  have e_619_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_0
  simp only [← c38463, ← c38464, ← c38465] at e_619_0
  have hr := e_619_0
  linear_combination hr

theorem publicBatchWrapper86_f12024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 7) = a (.wire 75 23) * a (.virt 14612) := by
  have c38466 := (publicBatchWrapper86_copies1202 a h).2.2.1
  have c38467 := (publicBatchWrapper86_copies1202 a h).2.2.2.1
  have c38468 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.1
  have e_619_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_1
  simp only [← c38466, ← c38467, ← c38468] at e_619_1
  have hr := e_619_1
  linear_combination hr

theorem publicBatchWrapper86_f12025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 11) = a (.wire 75 23) * a (.virt 14613) := by
  have c38469 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.1
  have c38470 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.1
  have c38471 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.1
  have e_619_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_2
  simp only [← c38469, ← c38470, ← c38471] at e_619_2
  have hr := e_619_2
  linear_combination hr

theorem publicBatchWrapper86_f12026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 15) = a (.wire 75 23) * a (.virt 14614) := by
  have c38472 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.1
  have c38473 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.1
  have c38474 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_619_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_3
  simp only [← c38472, ← c38473, ← c38474] at e_619_3
  have hr := e_619_3
  linear_combination hr

theorem publicBatchWrapper86_f12027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 19) = a (.wire 75 23) * a (.virt 14616) := by
  have c38475 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38476 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38477 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_4
  simp only [← c38475, ← c38476, ← c38477] at e_619_4
  have hr := e_619_4
  linear_combination hr

theorem publicBatchWrapper86_f12028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 23) = a (.wire 75 23) * a (.virt 14617) := by
  have c38478 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38479 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38480 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_5
  simp only [← c38478, ← c38479, ← c38480] at e_619_5
  have hr := e_619_5
  linear_combination hr

theorem publicBatchWrapper86_f12029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 27) = a (.wire 75 23) * a (.virt 14618) := by
  have c38481 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38482 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38483 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_6
  simp only [← c38481, ← c38482, ← c38483] at e_619_6
  have hr := e_619_6
  linear_combination hr

theorem publicBatchWrapper86_f12030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 31) = a (.wire 75 23) * a (.virt 14619) := by
  have c38484 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38485 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38486 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_7
  simp only [← c38484, ← c38485, ← c38486] at e_619_7
  have hr := e_619_7
  linear_combination hr

theorem publicBatchWrapper86_f12031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 35) = a (.wire 75 23) * a (.virt 14621) := by
  have c38487 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38488 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38489 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_8
  simp only [← c38487, ← c38488, ← c38489] at e_619_8
  have hr := e_619_8
  linear_combination hr

theorem publicBatchWrapper86_f12032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 39) = a (.wire 75 23) * a (.virt 14622) := by
  have c38490 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38491 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38492 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_9
  simp only [← c38490, ← c38491, ← c38492] at e_619_9
  have hr := e_619_9
  linear_combination hr

theorem publicBatchWrapper86_f12033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 43) = a (.wire 75 23) * a (.virt 14623) := by
  have c38493 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38494 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38495 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_619_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_10
  simp only [← c38493, ← c38494, ← c38495] at e_619_10
  have hr := e_619_10
  linear_combination hr

theorem publicBatchWrapper86_f12034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 47) = a (.wire 75 23) * a (.virt 14624) := by
  have c38496 := (publicBatchWrapper86_copies1203 a h).1
  have c38497 := (publicBatchWrapper86_copies1203 a h).2.1
  have c38498 := (publicBatchWrapper86_copies1203 a h).2.2.1
  have e_619_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_11
  simp only [← c38496, ← c38497, ← c38498] at e_619_11
  have hr := e_619_11
  linear_combination hr

theorem publicBatchWrapper86_f12035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 51) = a (.wire 75 23) * a (.virt 14626) := by
  have c38499 := (publicBatchWrapper86_copies1203 a h).2.2.2.1
  have c38500 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.1
  have c38501 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.1
  have e_619_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_12
  simp only [← c38499, ← c38500, ← c38501] at e_619_12
  have hr := e_619_12
  linear_combination hr

theorem publicBatchWrapper86_f12036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 55) = a (.wire 75 23) * a (.virt 14627) := by
  have c38502 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.1
  have c38503 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.1
  have c38504 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.1
  have e_619_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_13
  simp only [← c38502, ← c38503, ← c38504] at e_619_13
  have hr := e_619_13
  linear_combination hr

theorem publicBatchWrapper86_f12037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 59) = a (.wire 75 23) * a (.virt 14628) := by
  have c38505 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.1
  have c38506 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38507 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_14
  simp only [← c38505, ← c38506, ← c38507] at e_619_14
  have hr := e_619_14
  linear_combination hr

theorem publicBatchWrapper86_f12038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 63) = a (.wire 75 23) * a (.virt 14629) := by
  have c38508 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38509 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38510 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_15
  simp only [← c38508, ← c38509, ← c38510] at e_619_15
  have hr := e_619_15
  linear_combination hr

theorem publicBatchWrapper86_f12039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 67) = a (.wire 75 23) * a (.virt 14631) := by
  have c38511 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38512 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38513 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_16
  simp only [← c38511, ← c38512, ← c38513] at e_619_16
  have hr := e_619_16
  linear_combination hr

theorem publicBatchWrapper86_f12040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 71) = a (.wire 75 23) * a (.virt 14632) := by
  have c38514 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38515 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38516 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_17
  simp only [← c38514, ← c38515, ← c38516] at e_619_17
  have hr := e_619_17
  linear_combination hr

theorem publicBatchWrapper86_f12041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 75) = a (.wire 75 23) * a (.virt 14633) := by
  have c38517 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38518 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38519 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_18
  simp only [← c38517, ← c38518, ← c38519] at e_619_18
  have hr := e_619_18
  linear_combination hr

theorem publicBatchWrapper86_f12042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 79) = a (.wire 75 23) * a (.virt 14634) := by
  have c38520 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38521 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38522 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_19
  simp only [← c38520, ← c38521, ← c38522] at e_619_19
  have hr := e_619_19
  linear_combination hr

theorem publicBatchWrapper86_f12043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 3) = a (.wire 75 23) * a (.virt 14636) := by
  have c38523 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38524 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38525 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_0
  simp only [← c38523, ← c38524, ← c38525] at e_620_0
  have hr := e_620_0
  linear_combination hr

theorem publicBatchWrapper86_f12044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 7) = a (.wire 75 23) * a (.virt 14637) := by
  have c38526 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38527 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38528 := (publicBatchWrapper86_copies1204 a h).1
  have e_620_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_1
  simp only [← c38526, ← c38527, ← c38528] at e_620_1
  have hr := e_620_1
  linear_combination hr

theorem publicBatchWrapper86_f12045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 11) = a (.wire 75 23) * a (.virt 14638) := by
  have c38529 := (publicBatchWrapper86_copies1204 a h).2.1
  have c38530 := (publicBatchWrapper86_copies1204 a h).2.2.1
  have c38531 := (publicBatchWrapper86_copies1204 a h).2.2.2.1
  have e_620_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_2
  simp only [← c38529, ← c38530, ← c38531] at e_620_2
  have hr := e_620_2
  linear_combination hr

theorem publicBatchWrapper86_f12046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 15) = a (.wire 75 23) * a (.virt 14639) := by
  have c38532 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.1
  have c38533 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.1
  have c38534 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.1
  have e_620_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_3
  simp only [← c38532, ← c38533, ← c38534] at e_620_3
  have hr := e_620_3
  linear_combination hr

theorem publicBatchWrapper86_f12047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 19) = a (.wire 75 23) * a (.virt 14641) := by
  have c38535 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.1
  have c38536 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.1
  have c38537 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.1
  have e_620_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_4
  simp only [← c38535, ← c38536, ← c38537] at e_620_4
  have hr := e_620_4
  linear_combination hr

theorem publicBatchWrapper86_f12048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 23) = a (.wire 75 23) * a (.virt 14642) := by
  have c38538 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38539 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38540 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_5
  simp only [← c38538, ← c38539, ← c38540] at e_620_5
  have hr := e_620_5
  linear_combination hr

theorem publicBatchWrapper86_f12049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 27) = a (.wire 75 23) * a (.virt 14643) := by
  have c38541 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38542 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38543 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_6
  simp only [← c38541, ← c38542, ← c38543] at e_620_6
  have hr := e_620_6
  linear_combination hr

theorem publicBatchWrapper86_f12050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 31) = a (.wire 75 23) * a (.virt 14644) := by
  have c38544 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38545 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38546 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_7
  simp only [← c38544, ← c38545, ← c38546] at e_620_7
  have hr := e_620_7
  linear_combination hr

theorem publicBatchWrapper86_f12051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 35) = a (.wire 75 23) * a (.virt 14646) := by
  have c38547 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38548 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38549 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_8
  simp only [← c38547, ← c38548, ← c38549] at e_620_8
  have hr := e_620_8
  linear_combination hr

theorem publicBatchWrapper86_f12052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 39) = a (.wire 75 23) * a (.virt 14647) := by
  have c38550 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38551 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38552 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_9
  simp only [← c38550, ← c38551, ← c38552] at e_620_9
  have hr := e_620_9
  linear_combination hr

theorem publicBatchWrapper86_f12053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 43) = a (.wire 75 23) * a (.virt 14648) := by
  have c38553 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38554 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38555 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_10
  simp only [← c38553, ← c38554, ← c38555] at e_620_10
  have hr := e_620_10
  linear_combination hr

theorem publicBatchWrapper86_f12054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 47) = a (.wire 75 23) * a (.virt 14649) := by
  have c38556 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38557 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38558 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_11
  simp only [← c38556, ← c38557, ← c38558] at e_620_11
  have hr := e_620_11
  linear_combination hr

theorem publicBatchWrapper86_f12055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 51) = a (.wire 75 23) * a (.virt 14651) := by
  have c38559 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38560 := (publicBatchWrapper86_copies1205 a h).1
  have c38561 := (publicBatchWrapper86_copies1205 a h).2.1
  have e_620_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_12
  simp only [← c38559, ← c38560, ← c38561] at e_620_12
  have hr := e_620_12
  linear_combination hr

theorem publicBatchWrapper86_f12056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 55) = a (.wire 75 23) * a (.virt 14652) := by
  have c38562 := (publicBatchWrapper86_copies1205 a h).2.2.1
  have c38563 := (publicBatchWrapper86_copies1205 a h).2.2.2.1
  have c38564 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.1
  have e_620_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_13
  simp only [← c38562, ← c38563, ← c38564] at e_620_13
  have hr := e_620_13
  linear_combination hr

theorem publicBatchWrapper86_f12057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 59) = a (.wire 75 23) * a (.virt 14653) := by
  have c38565 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.1
  have c38566 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.1
  have c38567 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.1
  have e_620_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_14
  simp only [← c38565, ← c38566, ← c38567] at e_620_14
  have hr := e_620_14
  linear_combination hr

theorem publicBatchWrapper86_f12058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 63) = a (.wire 75 23) * a (.virt 14654) := by
  have c38568 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.1
  have c38569 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.1
  have c38570 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_620_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_15
  simp only [← c38568, ← c38569, ← c38570] at e_620_15
  have hr := e_620_15
  linear_combination hr

theorem publicBatchWrapper86_f12059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 67) = a (.wire 75 23) * a (.virt 14656) := by
  have c38571 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38572 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38573 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_16
  simp only [← c38571, ← c38572, ← c38573] at e_620_16
  have hr := e_620_16
  linear_combination hr

theorem publicBatchWrapper86_f12060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 71) = a (.wire 75 23) * a (.virt 14657) := by
  have c38574 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38575 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38576 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_17
  simp only [← c38574, ← c38575, ← c38576] at e_620_17
  have hr := e_620_17
  linear_combination hr

theorem publicBatchWrapper86_f12061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 75) = a (.wire 75 23) * a (.virt 14658) := by
  have c38577 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38578 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38579 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_18
  simp only [← c38577, ← c38578, ← c38579] at e_620_18
  have hr := e_620_18
  linear_combination hr

theorem publicBatchWrapper86_f12062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 79) = a (.wire 75 23) * a (.virt 14659) := by
  have c38580 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38581 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38582 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_19
  simp only [← c38580, ← c38581, ← c38582] at e_620_19
  have hr := e_620_19
  linear_combination hr

theorem publicBatchWrapper86_f12063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 3) = a (.wire 75 23) * a (.virt 14661) := by
  have c38583 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38584 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38585 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_0
  simp only [← c38583, ← c38584, ← c38585] at e_621_0
  have hr := e_621_0
  linear_combination hr

theorem publicBatchWrapper86_f12064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 7) = a (.wire 75 23) * a (.virt 14662) := by
  have c38586 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38587 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38588 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_1
  simp only [← c38586, ← c38587, ← c38588] at e_621_1
  have hr := e_621_1
  linear_combination hr

theorem publicBatchWrapper86_f12065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 11) = a (.wire 75 23) * a (.virt 14663) := by
  have c38589 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38590 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38591 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_621_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_2
  simp only [← c38589, ← c38590, ← c38591] at e_621_2
  have hr := e_621_2
  linear_combination hr

theorem publicBatchWrapper86_f12066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 15) = a (.wire 75 23) * a (.virt 14664) := by
  have c38592 := (publicBatchWrapper86_copies1206 a h).1
  have c38593 := (publicBatchWrapper86_copies1206 a h).2.1
  have c38594 := (publicBatchWrapper86_copies1206 a h).2.2.1
  have e_621_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_3
  simp only [← c38592, ← c38593, ← c38594] at e_621_3
  have hr := e_621_3
  linear_combination hr

theorem publicBatchWrapper86_f12067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 19) = a (.wire 75 23) * a (.virt 14666) := by
  have c38595 := (publicBatchWrapper86_copies1206 a h).2.2.2.1
  have c38596 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.1
  have c38597 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.1
  have e_621_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_4
  simp only [← c38595, ← c38596, ← c38597] at e_621_4
  have hr := e_621_4
  linear_combination hr

theorem publicBatchWrapper86_f12068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 23) = a (.wire 75 23) * a (.virt 14667) := by
  have c38598 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.1
  have c38599 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.1
  have c38600 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.1
  have e_621_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_5
  simp only [← c38598, ← c38599, ← c38600] at e_621_5
  have hr := e_621_5
  linear_combination hr

theorem publicBatchWrapper86_f12069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 27) = a (.wire 75 23) * a (.virt 14668) := by
  have c38601 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.1
  have c38602 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38603 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_6
  simp only [← c38601, ← c38602, ← c38603] at e_621_6
  have hr := e_621_6
  linear_combination hr

theorem publicBatchWrapper86_f12070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 31) = a (.wire 75 23) * a (.virt 14669) := by
  have c38604 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38605 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38606 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_7
  simp only [← c38604, ← c38605, ← c38606] at e_621_7
  have hr := e_621_7
  linear_combination hr

theorem publicBatchWrapper86_f12071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 35) = a (.wire 75 23) * a (.virt 14671) := by
  have c38607 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38608 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38609 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_8
  simp only [← c38607, ← c38608, ← c38609] at e_621_8
  have hr := e_621_8
  linear_combination hr

theorem publicBatchWrapper86_f12072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 39) = a (.wire 75 23) * a (.virt 14672) := by
  have c38610 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38611 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38612 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_9
  simp only [← c38610, ← c38611, ← c38612] at e_621_9
  have hr := e_621_9
  linear_combination hr

theorem publicBatchWrapper86_f12073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 43) = a (.wire 75 23) * a (.virt 14673) := by
  have c38613 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38614 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38615 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_10
  simp only [← c38613, ← c38614, ← c38615] at e_621_10
  have hr := e_621_10
  linear_combination hr

theorem publicBatchWrapper86_f12074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 47) = a (.wire 75 23) * a (.virt 14674) := by
  have c38616 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38617 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38618 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_11
  simp only [← c38616, ← c38617, ← c38618] at e_621_11
  have hr := e_621_11
  linear_combination hr

theorem publicBatchWrapper86_f12075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 51) = a (.wire 75 23) * a (.virt 14676) := by
  have c38619 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38620 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38621 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_12
  simp only [← c38619, ← c38620, ← c38621] at e_621_12
  have hr := e_621_12
  linear_combination hr

theorem publicBatchWrapper86_f12076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 55) = a (.wire 75 23) * a (.virt 14677) := by
  have c38622 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38623 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38624 := (publicBatchWrapper86_copies1207 a h).1
  have e_621_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_13
  simp only [← c38622, ← c38623, ← c38624] at e_621_13
  have hr := e_621_13
  linear_combination hr

theorem publicBatchWrapper86_f12077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 59) = a (.wire 75 23) * a (.virt 14678) := by
  have c38625 := (publicBatchWrapper86_copies1207 a h).2.1
  have c38626 := (publicBatchWrapper86_copies1207 a h).2.2.1
  have c38627 := (publicBatchWrapper86_copies1207 a h).2.2.2.1
  have e_621_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_14
  simp only [← c38625, ← c38626, ← c38627] at e_621_14
  have hr := e_621_14
  linear_combination hr

theorem publicBatchWrapper86_f12078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 63) = a (.wire 75 23) * a (.virt 14679) := by
  have c38628 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.1
  have c38629 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.1
  have c38630 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.1
  have e_621_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_15
  simp only [← c38628, ← c38629, ← c38630] at e_621_15
  have hr := e_621_15
  linear_combination hr

theorem publicBatchWrapper86_f12079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 67) = a (.wire 75 23) * a (.virt 14681) := by
  have c38631 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.1
  have c38632 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.1
  have c38633 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.1
  have e_621_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_16
  simp only [← c38631, ← c38632, ← c38633] at e_621_16
  have hr := e_621_16
  linear_combination hr

theorem publicBatchWrapper86_f12080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 71) = a (.wire 75 23) * a (.virt 14682) := by
  have c38634 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38635 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38636 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_17
  simp only [← c38634, ← c38635, ← c38636] at e_621_17
  have hr := e_621_17
  linear_combination hr

theorem publicBatchWrapper86_f12081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 75) = a (.wire 75 23) * a (.virt 14683) := by
  have c38637 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38638 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38639 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_18
  simp only [← c38637, ← c38638, ← c38639] at e_621_18
  have hr := e_621_18
  linear_combination hr

theorem publicBatchWrapper86_f12082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 79) = a (.wire 75 23) * a (.virt 14684) := by
  have c38640 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38641 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38642 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_19
  simp only [← c38640, ← c38641, ← c38642] at e_621_19
  have hr := e_621_19
  linear_combination hr

theorem publicBatchWrapper86_f12083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 3) = a (.wire 75 23) * a (.virt 14686) := by
  have c38643 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38644 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38645 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_0
  simp only [← c38643, ← c38644, ← c38645] at e_622_0
  have hr := e_622_0
  linear_combination hr

theorem publicBatchWrapper86_f12084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 7) = a (.wire 75 23) * a (.virt 14687) := by
  have c38646 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38647 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38648 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_1
  simp only [← c38646, ← c38647, ← c38648] at e_622_1
  have hr := e_622_1
  linear_combination hr

theorem publicBatchWrapper86_f12085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 11) = a (.wire 75 23) * a (.virt 14688) := by
  have c38649 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38650 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38651 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_2
  simp only [← c38649, ← c38650, ← c38651] at e_622_2
  have hr := e_622_2
  linear_combination hr

theorem publicBatchWrapper86_f12086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 15) = a (.wire 75 23) * a (.virt 14689) := by
  have c38652 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38653 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38654 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_3
  simp only [← c38652, ← c38653, ← c38654] at e_622_3
  have hr := e_622_3
  linear_combination hr

theorem publicBatchWrapper86_f12087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 19) = a (.wire 75 23) * a (.virt 14691) := by
  have c38655 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38656 := (publicBatchWrapper86_copies1208 a h).1
  have c38657 := (publicBatchWrapper86_copies1208 a h).2.1
  have e_622_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_4
  simp only [← c38655, ← c38656, ← c38657] at e_622_4
  have hr := e_622_4
  linear_combination hr

theorem publicBatchWrapper86_f12088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 23) = a (.wire 75 23) * a (.virt 14692) := by
  have c38658 := (publicBatchWrapper86_copies1208 a h).2.2.1
  have c38659 := (publicBatchWrapper86_copies1208 a h).2.2.2.1
  have c38660 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.1
  have e_622_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_5
  simp only [← c38658, ← c38659, ← c38660] at e_622_5
  have hr := e_622_5
  linear_combination hr

theorem publicBatchWrapper86_f12089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 27) = a (.wire 75 23) * a (.virt 14693) := by
  have c38661 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.1
  have c38662 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.1
  have c38663 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.1
  have e_622_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_6
  simp only [← c38661, ← c38662, ← c38663] at e_622_6
  have hr := e_622_6
  linear_combination hr

theorem publicBatchWrapper86_f12090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 31) = a (.wire 75 23) * a (.virt 14694) := by
  have c38664 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.1
  have c38665 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.1
  have c38666 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_622_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_7
  simp only [← c38664, ← c38665, ← c38666] at e_622_7
  have hr := e_622_7
  linear_combination hr

theorem publicBatchWrapper86_f12091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 35) = a (.wire 75 23) * a (.virt 14696) := by
  have c38667 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38668 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38669 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_8
  simp only [← c38667, ← c38668, ← c38669] at e_622_8
  have hr := e_622_8
  linear_combination hr

theorem publicBatchWrapper86_f12092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 39) = a (.wire 75 23) * a (.virt 14697) := by
  have c38670 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38671 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38672 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_9
  simp only [← c38670, ← c38671, ← c38672] at e_622_9
  have hr := e_622_9
  linear_combination hr

theorem publicBatchWrapper86_f12093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 43) = a (.wire 75 23) * a (.virt 14698) := by
  have c38673 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38674 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38675 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_10
  simp only [← c38673, ← c38674, ← c38675] at e_622_10
  have hr := e_622_10
  linear_combination hr

theorem publicBatchWrapper86_f12094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 47) = a (.wire 75 23) * a (.virt 14699) := by
  have c38676 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38677 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38678 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_11
  simp only [← c38676, ← c38677, ← c38678] at e_622_11
  have hr := e_622_11
  linear_combination hr

theorem publicBatchWrapper86_f12095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 51) = a (.wire 75 23) * a (.virt 14701) := by
  have c38679 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38680 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38681 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_12
  simp only [← c38679, ← c38680, ← c38681] at e_622_12
  have hr := e_622_12
  linear_combination hr

theorem publicBatchWrapper86_f12096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 55) = a (.wire 75 23) * a (.virt 14702) := by
  have c38682 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38683 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38684 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_13
  simp only [← c38682, ← c38683, ← c38684] at e_622_13
  have hr := e_622_13
  linear_combination hr

theorem publicBatchWrapper86_f12097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 59) = a (.wire 75 23) * a (.virt 14703) := by
  have c38685 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38686 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38687 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_622_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_14
  simp only [← c38685, ← c38686, ← c38687] at e_622_14
  have hr := e_622_14
  linear_combination hr

theorem publicBatchWrapper86_f12098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 63) = a (.wire 75 23) * a (.virt 14704) := by
  have c38688 := (publicBatchWrapper86_copies1209 a h).1
  have c38689 := (publicBatchWrapper86_copies1209 a h).2.1
  have c38690 := (publicBatchWrapper86_copies1209 a h).2.2.1
  have e_622_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_15
  simp only [← c38688, ← c38689, ← c38690] at e_622_15
  have hr := e_622_15
  linear_combination hr

theorem publicBatchWrapper86_f12099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 67) = a (.wire 75 23) * a (.virt 14706) := by
  have c38691 := (publicBatchWrapper86_copies1209 a h).2.2.2.1
  have c38692 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.1
  have c38693 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.1
  have e_622_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_16
  simp only [← c38691, ← c38692, ← c38693] at e_622_16
  have hr := e_622_16
  linear_combination hr

theorem publicBatchWrapper86_f12100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 71) = a (.wire 75 23) * a (.virt 14707) := by
  have c38694 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.1
  have c38695 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.1
  have c38696 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.1
  have e_622_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_17
  simp only [← c38694, ← c38695, ← c38696] at e_622_17
  have hr := e_622_17
  linear_combination hr

theorem publicBatchWrapper86_f12101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 75) = a (.wire 75 23) * a (.virt 14708) := by
  have c38697 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.1
  have c38698 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38699 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_18
  simp only [← c38697, ← c38698, ← c38699] at e_622_18
  have hr := e_622_18
  linear_combination hr

theorem publicBatchWrapper86_f12102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 79) = a (.wire 75 23) * a (.virt 14709) := by
  have c38700 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38701 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38702 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_19
  simp only [← c38700, ← c38701, ← c38702] at e_622_19
  have hr := e_622_19
  linear_combination hr

theorem publicBatchWrapper86_f12103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 3) = a (.wire 75 23) * a (.virt 14711) := by
  have c38703 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38704 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38705 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_0
  simp only [← c38703, ← c38704, ← c38705] at e_623_0
  have hr := e_623_0
  linear_combination hr

theorem publicBatchWrapper86_f12104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 7) = a (.wire 75 23) * a (.virt 14712) := by
  have c38706 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38707 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38708 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_1
  simp only [← c38706, ← c38707, ← c38708] at e_623_1
  have hr := e_623_1
  linear_combination hr

theorem publicBatchWrapper86_f12105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 11) = a (.wire 75 23) * a (.virt 14713) := by
  have c38709 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38710 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38711 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_2
  simp only [← c38709, ← c38710, ← c38711] at e_623_2
  have hr := e_623_2
  linear_combination hr

theorem publicBatchWrapper86_f12106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 15) = a (.wire 75 23) * a (.virt 14714) := by
  have c38712 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38713 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38714 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_3
  simp only [← c38712, ← c38713, ← c38714] at e_623_3
  have hr := e_623_3
  linear_combination hr

theorem publicBatchWrapper86_f12107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 19) = a (.wire 75 23) * a (.virt 14716) := by
  have c38715 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38716 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38717 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_4
  simp only [← c38715, ← c38716, ← c38717] at e_623_4
  have hr := e_623_4
  linear_combination hr

theorem publicBatchWrapper86_f12108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 23) = a (.wire 75 23) * a (.virt 14717) := by
  have c38718 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38719 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38720 := (publicBatchWrapper86_copies1210 a h).1
  have e_623_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_5
  simp only [← c38718, ← c38719, ← c38720] at e_623_5
  have hr := e_623_5
  linear_combination hr

theorem publicBatchWrapper86_f12109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 27) = a (.wire 75 23) * a (.virt 14718) := by
  have c38721 := (publicBatchWrapper86_copies1210 a h).2.1
  have c38722 := (publicBatchWrapper86_copies1210 a h).2.2.1
  have c38723 := (publicBatchWrapper86_copies1210 a h).2.2.2.1
  have e_623_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_6
  simp only [← c38721, ← c38722, ← c38723] at e_623_6
  have hr := e_623_6
  linear_combination hr

theorem publicBatchWrapper86_f12110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 31) = a (.wire 75 23) * a (.virt 14719) := by
  have c38724 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.1
  have c38725 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.1
  have c38726 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.1
  have e_623_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_7
  simp only [← c38724, ← c38725, ← c38726] at e_623_7
  have hr := e_623_7
  linear_combination hr

theorem publicBatchWrapper86_f12111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 35) = a (.wire 75 23) * a (.virt 14721) := by
  have c38727 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.1
  have c38728 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.1
  have c38729 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.1
  have e_623_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_8
  simp only [← c38727, ← c38728, ← c38729] at e_623_8
  have hr := e_623_8
  linear_combination hr

theorem publicBatchWrapper86_f12112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 39) = a (.wire 75 23) * a (.virt 14722) := by
  have c38730 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38731 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38732 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_9
  simp only [← c38730, ← c38731, ← c38732] at e_623_9
  have hr := e_623_9
  linear_combination hr

theorem publicBatchWrapper86_f12113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 43) = a (.wire 75 23) * a (.virt 14723) := by
  have c38733 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38734 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38735 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_10
  simp only [← c38733, ← c38734, ← c38735] at e_623_10
  have hr := e_623_10
  linear_combination hr

theorem publicBatchWrapper86_f12114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 47) = a (.wire 75 23) * a (.virt 14724) := by
  have c38736 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38737 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38738 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_11
  simp only [← c38736, ← c38737, ← c38738] at e_623_11
  have hr := e_623_11
  linear_combination hr

theorem publicBatchWrapper86_f12115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 51) = a (.wire 75 23) * a (.virt 14726) := by
  have c38739 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38740 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38741 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_12
  simp only [← c38739, ← c38740, ← c38741] at e_623_12
  have hr := e_623_12
  linear_combination hr

theorem publicBatchWrapper86_f12116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 55) = a (.wire 75 23) * a (.virt 14727) := by
  have c38742 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38743 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38744 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_13
  simp only [← c38742, ← c38743, ← c38744] at e_623_13
  have hr := e_623_13
  linear_combination hr

theorem publicBatchWrapper86_f12117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 59) = a (.wire 75 23) * a (.virt 14728) := by
  have c38745 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38746 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38747 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_14
  simp only [← c38745, ← c38746, ← c38747] at e_623_14
  have hr := e_623_14
  linear_combination hr

theorem publicBatchWrapper86_f12118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 63) = a (.wire 75 23) * a (.virt 14729) := by
  have c38748 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38749 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38750 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_15
  simp only [← c38748, ← c38749, ← c38750] at e_623_15
  have hr := e_623_15
  linear_combination hr

theorem publicBatchWrapper86_f12119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 67) = a (.wire 75 23) * a (.virt 14731) := by
  have c38751 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38752 := (publicBatchWrapper86_copies1211 a h).1
  have c38753 := (publicBatchWrapper86_copies1211 a h).2.1
  have e_623_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_16
  simp only [← c38751, ← c38752, ← c38753] at e_623_16
  have hr := e_623_16
  linear_combination hr

theorem publicBatchWrapper86_f12120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 71) = a (.wire 75 23) * a (.virt 14732) := by
  have c38754 := (publicBatchWrapper86_copies1211 a h).2.2.1
  have c38755 := (publicBatchWrapper86_copies1211 a h).2.2.2.1
  have c38756 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.1
  have e_623_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_17
  simp only [← c38754, ← c38755, ← c38756] at e_623_17
  have hr := e_623_17
  linear_combination hr

theorem publicBatchWrapper86_f12121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 75) = a (.wire 75 23) * a (.virt 14733) := by
  have c38757 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.1
  have c38758 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.1
  have c38759 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.1
  have e_623_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_18
  simp only [← c38757, ← c38758, ← c38759] at e_623_18
  have hr := e_623_18
  linear_combination hr

theorem publicBatchWrapper86_f12122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 79) = a (.wire 75 23) * a (.virt 14734) := by
  have c38760 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.1
  have c38761 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.1
  have c38762 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_623_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_19
  simp only [← c38760, ← c38761, ← c38762] at e_623_19
  have hr := e_623_19
  linear_combination hr

theorem publicBatchWrapper86_f12123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 3) = a (.wire 75 23) * a (.virt 14736) := by
  have c38763 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38764 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38765 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_0
  simp only [← c38763, ← c38764, ← c38765] at e_624_0
  have hr := e_624_0
  linear_combination hr

theorem publicBatchWrapper86_f12124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 7) = a (.wire 75 23) * a (.virt 14737) := by
  have c38766 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38767 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38768 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_1
  simp only [← c38766, ← c38767, ← c38768] at e_624_1
  have hr := e_624_1
  linear_combination hr

theorem publicBatchWrapper86_f12125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 11) = a (.wire 75 23) * a (.virt 14738) := by
  have c38769 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38770 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38771 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_2
  simp only [← c38769, ← c38770, ← c38771] at e_624_2
  have hr := e_624_2
  linear_combination hr

theorem publicBatchWrapper86_f12126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 15) = a (.wire 75 23) * a (.virt 14739) := by
  have c38772 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38773 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38774 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_3
  simp only [← c38772, ← c38773, ← c38774] at e_624_3
  have hr := e_624_3
  linear_combination hr

theorem publicBatchWrapper86_f12127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 19) = a (.wire 75 23) * a (.virt 14741) := by
  have c38775 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38776 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38777 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_4
  simp only [← c38775, ← c38776, ← c38777] at e_624_4
  have hr := e_624_4
  linear_combination hr

theorem publicBatchWrapper86_f12128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 23) = a (.wire 75 23) * a (.virt 14742) := by
  have c38778 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38779 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38780 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_5
  simp only [← c38778, ← c38779, ← c38780] at e_624_5
  have hr := e_624_5
  linear_combination hr

theorem publicBatchWrapper86_f12129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 27) = a (.wire 75 23) * a (.virt 14743) := by
  have c38781 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38782 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38783 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_624_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_6
  simp only [← c38781, ← c38782, ← c38783] at e_624_6
  have hr := e_624_6
  linear_combination hr

theorem publicBatchWrapper86_f12130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 31) = a (.wire 75 23) * a (.virt 14744) := by
  have c38784 := (publicBatchWrapper86_copies1212 a h).1
  have c38785 := (publicBatchWrapper86_copies1212 a h).2.1
  have c38786 := (publicBatchWrapper86_copies1212 a h).2.2.1
  have e_624_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_7
  simp only [← c38784, ← c38785, ← c38786] at e_624_7
  have hr := e_624_7
  linear_combination hr

theorem publicBatchWrapper86_f12131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 35) = a (.wire 75 23) * a (.virt 14746) := by
  have c38787 := (publicBatchWrapper86_copies1212 a h).2.2.2.1
  have c38788 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.1
  have c38789 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.1
  have e_624_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_8
  simp only [← c38787, ← c38788, ← c38789] at e_624_8
  have hr := e_624_8
  linear_combination hr

theorem publicBatchWrapper86_f12132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 39) = a (.wire 75 23) * a (.virt 14747) := by
  have c38790 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.1
  have c38791 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.1
  have c38792 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.1
  have e_624_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_9
  simp only [← c38790, ← c38791, ← c38792] at e_624_9
  have hr := e_624_9
  linear_combination hr

theorem publicBatchWrapper86_f12133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 43) = a (.wire 75 23) * a (.virt 14748) := by
  have c38793 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.1
  have c38794 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38795 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_10
  simp only [← c38793, ← c38794, ← c38795] at e_624_10
  have hr := e_624_10
  linear_combination hr

theorem publicBatchWrapper86_f12134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 47) = a (.wire 75 23) * a (.virt 14749) := by
  have c38796 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38797 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38798 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_11
  simp only [← c38796, ← c38797, ← c38798] at e_624_11
  have hr := e_624_11
  linear_combination hr

theorem publicBatchWrapper86_f12135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 51) = a (.wire 75 23) * a (.virt 14751) := by
  have c38799 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38800 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38801 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_12
  simp only [← c38799, ← c38800, ← c38801] at e_624_12
  have hr := e_624_12
  linear_combination hr

theorem publicBatchWrapper86_f12136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 55) = a (.wire 75 23) * a (.virt 14752) := by
  have c38802 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38803 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38804 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_13
  simp only [← c38802, ← c38803, ← c38804] at e_624_13
  have hr := e_624_13
  linear_combination hr

theorem publicBatchWrapper86_f12137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 59) = a (.wire 75 23) * a (.virt 14753) := by
  have c38805 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38806 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38807 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_14
  simp only [← c38805, ← c38806, ← c38807] at e_624_14
  have hr := e_624_14
  linear_combination hr

theorem publicBatchWrapper86_f12138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 63) = a (.wire 75 23) * a (.virt 14754) := by
  have c38808 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38809 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38810 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_15
  simp only [← c38808, ← c38809, ← c38810] at e_624_15
  have hr := e_624_15
  linear_combination hr

theorem publicBatchWrapper86_f12139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 67) = a (.wire 75 23) * a (.virt 14756) := by
  have c38811 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38812 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38813 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_16
  simp only [← c38811, ← c38812, ← c38813] at e_624_16
  have hr := e_624_16
  linear_combination hr

theorem publicBatchWrapper86_f12140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 71) = a (.wire 75 23) * a (.virt 14757) := by
  have c38814 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38815 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38816 := (publicBatchWrapper86_copies1213 a h).1
  have e_624_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_17
  simp only [← c38814, ← c38815, ← c38816] at e_624_17
  have hr := e_624_17
  linear_combination hr

theorem publicBatchWrapper86_f12141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 75) = a (.wire 75 23) * a (.virt 14758) := by
  have c38817 := (publicBatchWrapper86_copies1213 a h).2.1
  have c38818 := (publicBatchWrapper86_copies1213 a h).2.2.1
  have c38819 := (publicBatchWrapper86_copies1213 a h).2.2.2.1
  have e_624_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_18
  simp only [← c38817, ← c38818, ← c38819] at e_624_18
  have hr := e_624_18
  linear_combination hr

theorem publicBatchWrapper86_f12142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 79) = a (.wire 75 23) * a (.virt 14759) := by
  have c38820 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.1
  have c38821 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.1
  have c38822 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.1
  have e_624_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_19
  simp only [← c38820, ← c38821, ← c38822] at e_624_19
  have hr := e_624_19
  linear_combination hr

theorem publicBatchWrapper86_f12143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 3) = a (.wire 75 23) * a (.virt 14761) := by
  have c38823 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.1
  have c38824 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.1
  have c38825 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.1
  have e_625_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_0
  simp only [← c38823, ← c38824, ← c38825] at e_625_0
  have hr := e_625_0
  linear_combination hr

theorem publicBatchWrapper86_f12144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 7) = a (.wire 75 23) * a (.virt 14762) := by
  have c38826 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38827 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38828 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_1
  simp only [← c38826, ← c38827, ← c38828] at e_625_1
  have hr := e_625_1
  linear_combination hr

theorem publicBatchWrapper86_f12145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 11) = a (.wire 75 23) * a (.virt 14763) := by
  have c38829 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38830 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38831 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_2
  simp only [← c38829, ← c38830, ← c38831] at e_625_2
  have hr := e_625_2
  linear_combination hr

theorem publicBatchWrapper86_f12146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 15) = a (.wire 75 23) * a (.virt 14764) := by
  have c38832 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38833 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38834 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_3
  simp only [← c38832, ← c38833, ← c38834] at e_625_3
  have hr := e_625_3
  linear_combination hr

theorem publicBatchWrapper86_f12147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 19) = a (.wire 75 23) * a (.virt 14766) := by
  have c38835 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38836 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38837 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_4
  simp only [← c38835, ← c38836, ← c38837] at e_625_4
  have hr := e_625_4
  linear_combination hr

theorem publicBatchWrapper86_f12148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 23) = a (.wire 75 23) * a (.virt 14767) := by
  have c38838 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38839 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38840 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_5
  simp only [← c38838, ← c38839, ← c38840] at e_625_5
  have hr := e_625_5
  linear_combination hr

theorem publicBatchWrapper86_f12149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 27) = a (.wire 75 23) * a (.virt 14768) := by
  have c38841 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38842 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38843 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_6
  simp only [← c38841, ← c38842, ← c38843] at e_625_6
  have hr := e_625_6
  linear_combination hr

theorem publicBatchWrapper86_f12150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 31) = a (.wire 75 23) * a (.virt 14769) := by
  have c38844 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38845 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38846 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_7
  simp only [← c38844, ← c38845, ← c38846] at e_625_7
  have hr := e_625_7
  linear_combination hr

theorem publicBatchWrapper86_f12151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 35) = a (.wire 75 59) * a (.virt 14811) := by
  have c38847 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38848 := (publicBatchWrapper86_copies1214 a h).1
  have c38849 := (publicBatchWrapper86_copies1214 a h).2.1
  have e_625_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_8
  simp only [← c38847, ← c38848, ← c38849] at e_625_8
  have hr := e_625_8
  linear_combination hr

theorem publicBatchWrapper86_f12152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 39) = a (.wire 75 59) * a (.virt 14812) := by
  have c38850 := (publicBatchWrapper86_copies1214 a h).2.2.1
  have c38851 := (publicBatchWrapper86_copies1214 a h).2.2.2.1
  have c38852 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.1
  have e_625_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_9
  simp only [← c38850, ← c38851, ← c38852] at e_625_9
  have hr := e_625_9
  linear_combination hr

theorem publicBatchWrapper86_f12153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 43) = a (.wire 75 59) * a (.virt 14813) := by
  have c38853 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.1
  have c38854 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.1
  have c38855 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.1
  have e_625_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_10
  simp only [← c38853, ← c38854, ← c38855] at e_625_10
  have hr := e_625_10
  linear_combination hr

theorem publicBatchWrapper86_f12154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 47) = a (.wire 75 59) * a (.virt 14814) := by
  have c38856 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.1
  have c38857 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.1
  have c38858 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_625_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_11
  simp only [← c38856, ← c38857, ← c38858] at e_625_11
  have hr := e_625_11
  linear_combination hr

theorem publicBatchWrapper86_f12155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 51) = a (.wire 75 59) * a (.virt 14816) := by
  have c38859 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38860 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38861 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_12
  simp only [← c38859, ← c38860, ← c38861] at e_625_12
  have hr := e_625_12
  linear_combination hr

theorem publicBatchWrapper86_f12156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 55) = a (.wire 75 59) * a (.virt 14817) := by
  have c38862 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38863 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38864 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_13
  simp only [← c38862, ← c38863, ← c38864] at e_625_13
  have hr := e_625_13
  linear_combination hr

theorem publicBatchWrapper86_f12157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 59) = a (.wire 75 59) * a (.virt 14818) := by
  have c38865 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38866 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38867 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_14
  simp only [← c38865, ← c38866, ← c38867] at e_625_14
  have hr := e_625_14
  linear_combination hr

theorem publicBatchWrapper86_f12158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 63) = a (.wire 75 59) * a (.virt 14819) := by
  have c38868 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38869 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38870 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_15
  simp only [← c38868, ← c38869, ← c38870] at e_625_15
  have hr := e_625_15
  linear_combination hr

theorem publicBatchWrapper86_f12159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 67) = a (.wire 75 59) * a (.virt 14821) := by
  have c38871 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38872 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38873 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_16
  simp only [← c38871, ← c38872, ← c38873] at e_625_16
  have hr := e_625_16
  linear_combination hr

theorem publicBatchWrapper86_f12160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 71) = a (.wire 75 59) * a (.virt 14822) := by
  have c38874 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38875 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38876 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_17
  simp only [← c38874, ← c38875, ← c38876] at e_625_17
  have hr := e_625_17
  linear_combination hr

theorem publicBatchWrapper86_f12161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 75) = a (.wire 75 59) * a (.virt 14823) := by
  have c38877 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38878 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38879 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_625_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_18
  simp only [← c38877, ← c38878, ← c38879] at e_625_18
  have hr := e_625_18
  linear_combination hr

theorem publicBatchWrapper86_f12162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 79) = a (.wire 75 59) * a (.virt 14824) := by
  have c38880 := (publicBatchWrapper86_copies1215 a h).1
  have c38881 := (publicBatchWrapper86_copies1215 a h).2.1
  have c38882 := (publicBatchWrapper86_copies1215 a h).2.2.1
  have e_625_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_19
  simp only [← c38880, ← c38881, ← c38882] at e_625_19
  have hr := e_625_19
  linear_combination hr

theorem publicBatchWrapper86_f12163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 3) = a (.wire 75 59) * a (.virt 14826) := by
  have c38883 := (publicBatchWrapper86_copies1215 a h).2.2.2.1
  have c38884 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.1
  have c38885 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.1
  have e_626_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_0
  simp only [← c38883, ← c38884, ← c38885] at e_626_0
  have hr := e_626_0
  linear_combination hr

theorem publicBatchWrapper86_f12164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 7) = a (.wire 75 59) * a (.virt 14827) := by
  have c38886 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.1
  have c38887 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.1
  have c38888 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.1
  have e_626_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_1
  simp only [← c38886, ← c38887, ← c38888] at e_626_1
  have hr := e_626_1
  linear_combination hr

theorem publicBatchWrapper86_f12165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 11) = a (.wire 75 59) * a (.virt 14828) := by
  have c38889 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.1
  have c38890 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38891 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_2
  simp only [← c38889, ← c38890, ← c38891] at e_626_2
  have hr := e_626_2
  linear_combination hr

theorem publicBatchWrapper86_f12166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 15) = a (.wire 75 59) * a (.virt 14829) := by
  have c38892 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38893 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38894 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_3
  simp only [← c38892, ← c38893, ← c38894] at e_626_3
  have hr := e_626_3
  linear_combination hr

theorem publicBatchWrapper86_f12167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 19) = a (.wire 75 59) * a (.virt 14831) := by
  have c38895 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38896 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38897 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_4
  simp only [← c38895, ← c38896, ← c38897] at e_626_4
  have hr := e_626_4
  linear_combination hr

theorem publicBatchWrapper86_f12168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 23) = a (.wire 75 59) * a (.virt 14832) := by
  have c38898 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38899 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38900 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_5
  simp only [← c38898, ← c38899, ← c38900] at e_626_5
  have hr := e_626_5
  linear_combination hr

theorem publicBatchWrapper86_f12169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 27) = a (.wire 75 59) * a (.virt 14833) := by
  have c38901 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38902 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38903 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_6
  simp only [← c38901, ← c38902, ← c38903] at e_626_6
  have hr := e_626_6
  linear_combination hr

theorem publicBatchWrapper86_f12170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 31) = a (.wire 75 59) * a (.virt 14834) := by
  have c38904 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38905 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38906 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_7
  simp only [← c38904, ← c38905, ← c38906] at e_626_7
  have hr := e_626_7
  linear_combination hr

theorem publicBatchWrapper86_f12171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 35) = a (.wire 75 59) * a (.virt 14836) := by
  have c38907 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38908 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38909 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_8
  simp only [← c38907, ← c38908, ← c38909] at e_626_8
  have hr := e_626_8
  linear_combination hr

theorem publicBatchWrapper86_f12172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 39) = a (.wire 75 59) * a (.virt 14837) := by
  have c38910 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38911 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38912 := (publicBatchWrapper86_copies1216 a h).1
  have e_626_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_9
  simp only [← c38910, ← c38911, ← c38912] at e_626_9
  have hr := e_626_9
  linear_combination hr

theorem publicBatchWrapper86_f12173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 43) = a (.wire 75 59) * a (.virt 14838) := by
  have c38913 := (publicBatchWrapper86_copies1216 a h).2.1
  have c38914 := (publicBatchWrapper86_copies1216 a h).2.2.1
  have c38915 := (publicBatchWrapper86_copies1216 a h).2.2.2.1
  have e_626_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_10
  simp only [← c38913, ← c38914, ← c38915] at e_626_10
  have hr := e_626_10
  linear_combination hr

theorem publicBatchWrapper86_f12174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 47) = a (.wire 75 59) * a (.virt 14839) := by
  have c38916 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.1
  have c38917 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.1
  have c38918 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.1
  have e_626_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_11
  simp only [← c38916, ← c38917, ← c38918] at e_626_11
  have hr := e_626_11
  linear_combination hr

theorem publicBatchWrapper86_f12175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 51) = a (.wire 75 59) * a (.virt 14841) := by
  have c38919 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.1
  have c38920 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.1
  have c38921 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.1
  have e_626_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_12
  simp only [← c38919, ← c38920, ← c38921] at e_626_12
  have hr := e_626_12
  linear_combination hr

theorem publicBatchWrapper86_f12176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 55) = a (.wire 75 59) * a (.virt 14842) := by
  have c38922 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38923 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38924 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_13
  simp only [← c38922, ← c38923, ← c38924] at e_626_13
  have hr := e_626_13
  linear_combination hr

theorem publicBatchWrapper86_f12177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 59) = a (.wire 75 59) * a (.virt 14843) := by
  have c38925 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38926 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38927 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_14
  simp only [← c38925, ← c38926, ← c38927] at e_626_14
  have hr := e_626_14
  linear_combination hr

theorem publicBatchWrapper86_f12178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 63) = a (.wire 75 59) * a (.virt 14844) := by
  have c38928 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38929 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38930 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_15
  simp only [← c38928, ← c38929, ← c38930] at e_626_15
  have hr := e_626_15
  linear_combination hr

theorem publicBatchWrapper86_f12179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 67) = a (.wire 75 59) * a (.virt 14846) := by
  have c38931 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38932 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38933 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_16
  simp only [← c38931, ← c38932, ← c38933] at e_626_16
  have hr := e_626_16
  linear_combination hr

theorem publicBatchWrapper86_f12180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 71) = a (.wire 75 59) * a (.virt 14847) := by
  have c38934 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38935 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38936 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_17
  simp only [← c38934, ← c38935, ← c38936] at e_626_17
  have hr := e_626_17
  linear_combination hr

theorem publicBatchWrapper86_f12181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 75) = a (.wire 75 59) * a (.virt 14848) := by
  have c38937 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38938 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38939 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_18
  simp only [← c38937, ← c38938, ← c38939] at e_626_18
  have hr := e_626_18
  linear_combination hr

theorem publicBatchWrapper86_f12182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 79) = a (.wire 75 59) * a (.virt 14849) := by
  have c38940 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38941 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38942 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_19
  simp only [← c38940, ← c38941, ← c38942] at e_626_19
  have hr := e_626_19
  linear_combination hr

theorem publicBatchWrapper86_f12183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 3) = a (.wire 75 59) * a (.virt 14851) := by
  have c38943 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38944 := (publicBatchWrapper86_copies1217 a h).1
  have c38945 := (publicBatchWrapper86_copies1217 a h).2.1
  have e_627_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_0
  simp only [← c38943, ← c38944, ← c38945] at e_627_0
  have hr := e_627_0
  linear_combination hr

theorem publicBatchWrapper86_f12184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 7) = a (.wire 75 59) * a (.virt 14852) := by
  have c38946 := (publicBatchWrapper86_copies1217 a h).2.2.1
  have c38947 := (publicBatchWrapper86_copies1217 a h).2.2.2.1
  have c38948 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.1
  have e_627_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_1
  simp only [← c38946, ← c38947, ← c38948] at e_627_1
  have hr := e_627_1
  linear_combination hr

theorem publicBatchWrapper86_f12185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 11) = a (.wire 75 59) * a (.virt 14853) := by
  have c38949 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.1
  have c38950 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.1
  have c38951 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.1
  have e_627_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_2
  simp only [← c38949, ← c38950, ← c38951] at e_627_2
  have hr := e_627_2
  linear_combination hr

theorem publicBatchWrapper86_f12186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 15) = a (.wire 75 59) * a (.virt 14854) := by
  have c38952 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.1
  have c38953 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.1
  have c38954 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_627_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_3
  simp only [← c38952, ← c38953, ← c38954] at e_627_3
  have hr := e_627_3
  linear_combination hr

theorem publicBatchWrapper86_f12187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 19) = a (.wire 75 59) * a (.virt 14856) := by
  have c38955 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38956 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38957 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_4
  simp only [← c38955, ← c38956, ← c38957] at e_627_4
  have hr := e_627_4
  linear_combination hr

theorem publicBatchWrapper86_f12188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 23) = a (.wire 75 59) * a (.virt 14857) := by
  have c38958 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38959 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38960 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_5
  simp only [← c38958, ← c38959, ← c38960] at e_627_5
  have hr := e_627_5
  linear_combination hr

theorem publicBatchWrapper86_f12189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 27) = a (.wire 75 59) * a (.virt 14858) := by
  have c38961 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38962 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38963 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_6
  simp only [← c38961, ← c38962, ← c38963] at e_627_6
  have hr := e_627_6
  linear_combination hr

theorem publicBatchWrapper86_f12190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 31) = a (.wire 75 59) * a (.virt 14859) := by
  have c38964 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38965 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38966 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_7
  simp only [← c38964, ← c38965, ← c38966] at e_627_7
  have hr := e_627_7
  linear_combination hr

theorem publicBatchWrapper86_f12191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 35) = a (.wire 75 59) * a (.virt 14861) := by
  have c38967 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38968 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38969 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_8
  simp only [← c38967, ← c38968, ← c38969] at e_627_8
  have hr := e_627_8
  linear_combination hr

theorem publicBatchWrapper86_f12192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 39) = a (.wire 75 59) * a (.virt 14862) := by
  have c38970 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38971 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38972 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_9
  simp only [← c38970, ← c38971, ← c38972] at e_627_9
  have hr := e_627_9
  linear_combination hr

theorem publicBatchWrapper86_f12193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 43) = a (.wire 75 59) * a (.virt 14863) := by
  have c38973 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38974 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38975 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_627_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_10
  simp only [← c38973, ← c38974, ← c38975] at e_627_10
  have hr := e_627_10
  linear_combination hr

theorem publicBatchWrapper86_f12194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 47) = a (.wire 75 59) * a (.virt 14864) := by
  have c38976 := (publicBatchWrapper86_copies1218 a h).1
  have c38977 := (publicBatchWrapper86_copies1218 a h).2.1
  have c38978 := (publicBatchWrapper86_copies1218 a h).2.2.1
  have e_627_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_11
  simp only [← c38976, ← c38977, ← c38978] at e_627_11
  have hr := e_627_11
  linear_combination hr

theorem publicBatchWrapper86_f12195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 51) = a (.wire 75 59) * a (.virt 14866) := by
  have c38979 := (publicBatchWrapper86_copies1218 a h).2.2.2.1
  have c38980 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.1
  have c38981 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.1
  have e_627_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_12
  simp only [← c38979, ← c38980, ← c38981] at e_627_12
  have hr := e_627_12
  linear_combination hr

theorem publicBatchWrapper86_f12196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 55) = a (.wire 75 59) * a (.virt 14867) := by
  have c38982 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.1
  have c38983 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.1
  have c38984 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.1
  have e_627_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_13
  simp only [← c38982, ← c38983, ← c38984] at e_627_13
  have hr := e_627_13
  linear_combination hr

theorem publicBatchWrapper86_f12197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 59) = a (.wire 75 59) * a (.virt 14868) := by
  have c38985 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.1
  have c38986 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38987 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_14
  simp only [← c38985, ← c38986, ← c38987] at e_627_14
  have hr := e_627_14
  linear_combination hr

theorem publicBatchWrapper86_f12198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 63) = a (.wire 75 59) * a (.virt 14869) := by
  have c38988 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38989 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38990 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_15
  simp only [← c38988, ← c38989, ← c38990] at e_627_15
  have hr := e_627_15
  linear_combination hr

theorem publicBatchWrapper86_f12199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 67) = a (.wire 75 59) * a (.virt 14871) := by
  have c38991 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38992 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38993 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_16
  simp only [← c38991, ← c38992, ← c38993] at e_627_16
  have hr := e_627_16
  linear_combination hr

theorem publicBatchWrapper86_f12200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 71) = a (.wire 75 59) * a (.virt 14872) := by
  have c38994 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38995 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38996 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_17
  simp only [← c38994, ← c38995, ← c38996] at e_627_17
  have hr := e_627_17
  linear_combination hr

theorem publicBatchWrapper86_f12201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 75) = a (.wire 75 59) * a (.virt 14873) := by
  have c38997 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38998 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38999 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_18
  simp only [← c38997, ← c38998, ← c38999] at e_627_18
  have hr := e_627_18
  linear_combination hr

theorem publicBatchWrapper86_f12202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 79) = a (.wire 75 59) * a (.virt 14874) := by
  have c39000 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39001 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39002 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_19
  simp only [← c39000, ← c39001, ← c39002] at e_627_19
  have hr := e_627_19
  linear_combination hr

theorem publicBatchWrapper86_f12203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 3) = a (.wire 75 59) * a (.virt 14876) := by
  have c39003 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39004 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39005 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_0
  simp only [← c39003, ← c39004, ← c39005] at e_628_0
  have hr := e_628_0
  linear_combination hr

theorem publicBatchWrapper86_f12204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 7) = a (.wire 75 59) * a (.virt 14877) := by
  have c39006 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39007 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39008 := (publicBatchWrapper86_copies1219 a h).1
  have e_628_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_1
  simp only [← c39006, ← c39007, ← c39008] at e_628_1
  have hr := e_628_1
  linear_combination hr

theorem publicBatchWrapper86_f12205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 11) = a (.wire 75 59) * a (.virt 14878) := by
  have c39009 := (publicBatchWrapper86_copies1219 a h).2.1
  have c39010 := (publicBatchWrapper86_copies1219 a h).2.2.1
  have c39011 := (publicBatchWrapper86_copies1219 a h).2.2.2.1
  have e_628_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_2
  simp only [← c39009, ← c39010, ← c39011] at e_628_2
  have hr := e_628_2
  linear_combination hr

theorem publicBatchWrapper86_f12206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 15) = a (.wire 75 59) * a (.virt 14879) := by
  have c39012 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.1
  have c39013 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.1
  have c39014 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.1
  have e_628_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_3
  simp only [← c39012, ← c39013, ← c39014] at e_628_3
  have hr := e_628_3
  linear_combination hr

theorem publicBatchWrapper86_f12207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 19) = a (.wire 75 59) * a (.virt 14881) := by
  have c39015 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.1
  have c39016 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.1
  have c39017 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.1
  have e_628_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_4
  simp only [← c39015, ← c39016, ← c39017] at e_628_4
  have hr := e_628_4
  linear_combination hr

theorem publicBatchWrapper86_f12208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 23) = a (.wire 75 59) * a (.virt 14882) := by
  have c39018 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39019 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39020 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_5
  simp only [← c39018, ← c39019, ← c39020] at e_628_5
  have hr := e_628_5
  linear_combination hr

theorem publicBatchWrapper86_f12209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 27) = a (.wire 75 59) * a (.virt 14883) := by
  have c39021 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39022 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39023 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_6
  simp only [← c39021, ← c39022, ← c39023] at e_628_6
  have hr := e_628_6
  linear_combination hr

theorem publicBatchWrapper86_f12210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 31) = a (.wire 75 59) * a (.virt 14884) := by
  have c39024 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39025 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39026 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_7
  simp only [← c39024, ← c39025, ← c39026] at e_628_7
  have hr := e_628_7
  linear_combination hr

theorem publicBatchWrapper86_f12211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 35) = a (.wire 75 59) * a (.virt 14886) := by
  have c39027 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39028 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39029 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_8
  simp only [← c39027, ← c39028, ← c39029] at e_628_8
  have hr := e_628_8
  linear_combination hr

theorem publicBatchWrapper86_f12212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 39) = a (.wire 75 59) * a (.virt 14887) := by
  have c39030 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39031 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39032 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_9
  simp only [← c39030, ← c39031, ← c39032] at e_628_9
  have hr := e_628_9
  linear_combination hr

theorem publicBatchWrapper86_f12213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 43) = a (.wire 75 59) * a (.virt 14888) := by
  have c39033 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39034 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39035 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_10
  simp only [← c39033, ← c39034, ← c39035] at e_628_10
  have hr := e_628_10
  linear_combination hr

theorem publicBatchWrapper86_f12214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 47) = a (.wire 75 59) * a (.virt 14889) := by
  have c39036 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39037 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39038 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_11
  simp only [← c39036, ← c39037, ← c39038] at e_628_11
  have hr := e_628_11
  linear_combination hr

theorem publicBatchWrapper86_f12215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 51) = a (.wire 75 59) * a (.virt 14891) := by
  have c39039 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39040 := (publicBatchWrapper86_copies1220 a h).1
  have c39041 := (publicBatchWrapper86_copies1220 a h).2.1
  have e_628_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_12
  simp only [← c39039, ← c39040, ← c39041] at e_628_12
  have hr := e_628_12
  linear_combination hr

theorem publicBatchWrapper86_f12216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 55) = a (.wire 75 59) * a (.virt 14892) := by
  have c39042 := (publicBatchWrapper86_copies1220 a h).2.2.1
  have c39043 := (publicBatchWrapper86_copies1220 a h).2.2.2.1
  have c39044 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.1
  have e_628_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_13
  simp only [← c39042, ← c39043, ← c39044] at e_628_13
  have hr := e_628_13
  linear_combination hr

theorem publicBatchWrapper86_f12217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 59) = a (.wire 75 59) * a (.virt 14893) := by
  have c39045 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.1
  have c39046 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.1
  have c39047 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.1
  have e_628_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_14
  simp only [← c39045, ← c39046, ← c39047] at e_628_14
  have hr := e_628_14
  linear_combination hr

theorem publicBatchWrapper86_f12218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 63) = a (.wire 75 59) * a (.virt 14894) := by
  have c39048 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.1
  have c39049 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.1
  have c39050 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_628_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_15
  simp only [← c39048, ← c39049, ← c39050] at e_628_15
  have hr := e_628_15
  linear_combination hr

theorem publicBatchWrapper86_f12219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 67) = a (.wire 75 59) * a (.virt 14896) := by
  have c39051 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39052 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39053 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_16
  simp only [← c39051, ← c39052, ← c39053] at e_628_16
  have hr := e_628_16
  linear_combination hr

theorem publicBatchWrapper86_f12220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 71) = a (.wire 75 59) * a (.virt 14897) := by
  have c39054 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39055 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39056 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_17
  simp only [← c39054, ← c39055, ← c39056] at e_628_17
  have hr := e_628_17
  linear_combination hr

theorem publicBatchWrapper86_f12221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 75) = a (.wire 75 59) * a (.virt 14898) := by
  have c39057 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39058 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39059 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_18
  simp only [← c39057, ← c39058, ← c39059] at e_628_18
  have hr := e_628_18
  linear_combination hr

theorem publicBatchWrapper86_f12222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 79) = a (.wire 75 59) * a (.virt 14899) := by
  have c39060 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39061 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39062 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_19
  simp only [← c39060, ← c39061, ← c39062] at e_628_19
  have hr := e_628_19
  linear_combination hr

theorem publicBatchWrapper86_f12223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 3) = a (.wire 75 59) * a (.virt 14901) := by
  have c39063 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39064 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39065 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_0
  simp only [← c39063, ← c39064, ← c39065] at e_629_0
  have hr := e_629_0
  linear_combination hr

theorem publicBatchWrapper86_f12224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 7) = a (.wire 75 59) * a (.virt 14902) := by
  have c39066 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39067 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39068 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_1
  simp only [← c39066, ← c39067, ← c39068] at e_629_1
  have hr := e_629_1
  linear_combination hr

theorem publicBatchWrapper86_f12225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 11) = a (.wire 75 59) * a (.virt 14903) := by
  have c39069 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39070 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39071 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_629_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_2
  simp only [← c39069, ← c39070, ← c39071] at e_629_2
  have hr := e_629_2
  linear_combination hr

theorem publicBatchWrapper86_f12226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 15) = a (.wire 75 59) * a (.virt 14904) := by
  have c39072 := (publicBatchWrapper86_copies1221 a h).1
  have c39073 := (publicBatchWrapper86_copies1221 a h).2.1
  have c39074 := (publicBatchWrapper86_copies1221 a h).2.2.1
  have e_629_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_3
  simp only [← c39072, ← c39073, ← c39074] at e_629_3
  have hr := e_629_3
  linear_combination hr

theorem publicBatchWrapper86_f12227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 19) = a (.wire 75 59) * a (.virt 14906) := by
  have c39075 := (publicBatchWrapper86_copies1221 a h).2.2.2.1
  have c39076 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.1
  have c39077 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.1
  have e_629_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_4
  simp only [← c39075, ← c39076, ← c39077] at e_629_4
  have hr := e_629_4
  linear_combination hr

theorem publicBatchWrapper86_f12228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 23) = a (.wire 75 59) * a (.virt 14907) := by
  have c39078 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.1
  have c39079 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.1
  have c39080 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.1
  have e_629_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_5
  simp only [← c39078, ← c39079, ← c39080] at e_629_5
  have hr := e_629_5
  linear_combination hr

theorem publicBatchWrapper86_f12229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 27) = a (.wire 75 59) * a (.virt 14908) := by
  have c39081 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.1
  have c39082 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39083 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_6
  simp only [← c39081, ← c39082, ← c39083] at e_629_6
  have hr := e_629_6
  linear_combination hr

theorem publicBatchWrapper86_f12230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 31) = a (.wire 75 59) * a (.virt 14909) := by
  have c39084 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39085 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39086 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_7
  simp only [← c39084, ← c39085, ← c39086] at e_629_7
  have hr := e_629_7
  linear_combination hr

theorem publicBatchWrapper86_f12231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 35) = a (.wire 75 59) * a (.virt 14911) := by
  have c39087 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39088 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39089 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_8
  simp only [← c39087, ← c39088, ← c39089] at e_629_8
  have hr := e_629_8
  linear_combination hr

theorem publicBatchWrapper86_f12232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 39) = a (.wire 75 59) * a (.virt 14912) := by
  have c39090 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39091 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39092 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_9
  simp only [← c39090, ← c39091, ← c39092] at e_629_9
  have hr := e_629_9
  linear_combination hr

theorem publicBatchWrapper86_f12233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 43) = a (.wire 75 59) * a (.virt 14913) := by
  have c39093 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39094 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39095 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_10
  simp only [← c39093, ← c39094, ← c39095] at e_629_10
  have hr := e_629_10
  linear_combination hr

theorem publicBatchWrapper86_f12234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 47) = a (.wire 75 59) * a (.virt 14914) := by
  have c39096 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39097 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39098 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_11
  simp only [← c39096, ← c39097, ← c39098] at e_629_11
  have hr := e_629_11
  linear_combination hr

theorem publicBatchWrapper86_f12235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 51) = a (.wire 75 59) * a (.virt 14916) := by
  have c39099 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39100 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39101 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_12
  simp only [← c39099, ← c39100, ← c39101] at e_629_12
  have hr := e_629_12
  linear_combination hr

theorem publicBatchWrapper86_f12236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 55) = a (.wire 75 59) * a (.virt 14917) := by
  have c39102 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39103 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39104 := (publicBatchWrapper86_copies1222 a h).1
  have e_629_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_13
  simp only [← c39102, ← c39103, ← c39104] at e_629_13
  have hr := e_629_13
  linear_combination hr

theorem publicBatchWrapper86_f12237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 59) = a (.wire 75 59) * a (.virt 14918) := by
  have c39105 := (publicBatchWrapper86_copies1222 a h).2.1
  have c39106 := (publicBatchWrapper86_copies1222 a h).2.2.1
  have c39107 := (publicBatchWrapper86_copies1222 a h).2.2.2.1
  have e_629_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_14
  simp only [← c39105, ← c39106, ← c39107] at e_629_14
  have hr := e_629_14
  linear_combination hr

theorem publicBatchWrapper86_f12238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 63) = a (.wire 75 59) * a (.virt 14919) := by
  have c39108 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.1
  have c39109 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.1
  have c39110 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.1
  have e_629_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_15
  simp only [← c39108, ← c39109, ← c39110] at e_629_15
  have hr := e_629_15
  linear_combination hr

theorem publicBatchWrapper86_f12239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 67) = a (.wire 75 59) * a (.virt 14921) := by
  have c39111 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.1
  have c39112 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.1
  have c39113 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.1
  have e_629_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_16
  simp only [← c39111, ← c39112, ← c39113] at e_629_16
  have hr := e_629_16
  linear_combination hr

theorem publicBatchWrapper86_f12240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 71) = a (.wire 75 59) * a (.virt 14922) := by
  have c39114 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39115 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39116 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_17
  simp only [← c39114, ← c39115, ← c39116] at e_629_17
  have hr := e_629_17
  linear_combination hr

theorem publicBatchWrapper86_f12241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 75) = a (.wire 75 59) * a (.virt 14923) := by
  have c39117 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39118 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39119 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_18
  simp only [← c39117, ← c39118, ← c39119] at e_629_18
  have hr := e_629_18
  linear_combination hr

theorem publicBatchWrapper86_f12242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 79) = a (.wire 75 59) * a (.virt 14924) := by
  have c39120 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39121 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39122 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_19
  simp only [← c39120, ← c39121, ← c39122] at e_629_19
  have hr := e_629_19
  linear_combination hr

theorem publicBatchWrapper86_f12243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 3) = a (.wire 75 59) * a (.virt 14926) := by
  have c39123 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39124 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39125 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_0
  simp only [← c39123, ← c39124, ← c39125] at e_630_0
  have hr := e_630_0
  linear_combination hr

theorem publicBatchWrapper86_f12244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 7) = a (.wire 75 59) * a (.virt 14927) := by
  have c39126 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39127 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39128 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_1
  simp only [← c39126, ← c39127, ← c39128] at e_630_1
  have hr := e_630_1
  linear_combination hr

theorem publicBatchWrapper86_f12245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 11) = a (.wire 75 59) * a (.virt 14928) := by
  have c39129 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39130 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39131 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_2
  simp only [← c39129, ← c39130, ← c39131] at e_630_2
  have hr := e_630_2
  linear_combination hr

theorem publicBatchWrapper86_f12246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 15) = a (.wire 75 59) * a (.virt 14929) := by
  have c39132 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39133 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39134 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_3
  simp only [← c39132, ← c39133, ← c39134] at e_630_3
  have hr := e_630_3
  linear_combination hr

theorem publicBatchWrapper86_f12247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 19) = a (.wire 75 59) * a (.virt 14931) := by
  have c39135 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39136 := (publicBatchWrapper86_copies1223 a h).1
  have c39137 := (publicBatchWrapper86_copies1223 a h).2.1
  have e_630_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_4
  simp only [← c39135, ← c39136, ← c39137] at e_630_4
  have hr := e_630_4
  linear_combination hr

theorem publicBatchWrapper86_f12248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 23) = a (.wire 75 59) * a (.virt 14932) := by
  have c39138 := (publicBatchWrapper86_copies1223 a h).2.2.1
  have c39139 := (publicBatchWrapper86_copies1223 a h).2.2.2.1
  have c39140 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.1
  have e_630_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_5
  simp only [← c39138, ← c39139, ← c39140] at e_630_5
  have hr := e_630_5
  linear_combination hr

theorem publicBatchWrapper86_f12249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 27) = a (.wire 75 59) * a (.virt 14933) := by
  have c39141 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.1
  have c39142 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.1
  have c39143 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.1
  have e_630_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_6
  simp only [← c39141, ← c39142, ← c39143] at e_630_6
  have hr := e_630_6
  linear_combination hr

theorem publicBatchWrapper86_f12250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 31) = a (.wire 75 59) * a (.virt 14934) := by
  have c39144 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.1
  have c39145 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.1
  have c39146 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_630_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_7
  simp only [← c39144, ← c39145, ← c39146] at e_630_7
  have hr := e_630_7
  linear_combination hr

theorem publicBatchWrapper86_f12251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 35) = a (.wire 75 59) * a (.virt 14936) := by
  have c39147 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39148 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39149 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_8
  simp only [← c39147, ← c39148, ← c39149] at e_630_8
  have hr := e_630_8
  linear_combination hr

theorem publicBatchWrapper86_f12252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 39) = a (.wire 75 59) * a (.virt 14937) := by
  have c39150 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39151 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39152 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_9
  simp only [← c39150, ← c39151, ← c39152] at e_630_9
  have hr := e_630_9
  linear_combination hr

theorem publicBatchWrapper86_f12253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 43) = a (.wire 75 59) * a (.virt 14938) := by
  have c39153 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39154 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39155 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_10
  simp only [← c39153, ← c39154, ← c39155] at e_630_10
  have hr := e_630_10
  linear_combination hr

theorem publicBatchWrapper86_f12254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 47) = a (.wire 75 59) * a (.virt 14939) := by
  have c39156 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39157 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39158 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_11
  simp only [← c39156, ← c39157, ← c39158] at e_630_11
  have hr := e_630_11
  linear_combination hr

theorem publicBatchWrapper86_f12255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 51) = a (.wire 75 59) * a (.virt 14941) := by
  have c39159 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39160 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39161 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_12
  simp only [← c39159, ← c39160, ← c39161] at e_630_12
  have hr := e_630_12
  linear_combination hr

theorem publicBatchWrapper86_f12256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 55) = a (.wire 75 59) * a (.virt 14942) := by
  have c39162 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39163 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39164 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_13
  simp only [← c39162, ← c39163, ← c39164] at e_630_13
  have hr := e_630_13
  linear_combination hr

theorem publicBatchWrapper86_f12257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 59) = a (.wire 75 59) * a (.virt 14943) := by
  have c39165 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39166 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39167 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_630_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_14
  simp only [← c39165, ← c39166, ← c39167] at e_630_14
  have hr := e_630_14
  linear_combination hr

theorem publicBatchWrapper86_f12258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 63) = a (.wire 75 59) * a (.virt 14944) := by
  have c39168 := (publicBatchWrapper86_copies1224 a h).1
  have c39169 := (publicBatchWrapper86_copies1224 a h).2.1
  have c39170 := (publicBatchWrapper86_copies1224 a h).2.2.1
  have e_630_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_15
  simp only [← c39168, ← c39169, ← c39170] at e_630_15
  have hr := e_630_15
  linear_combination hr

theorem publicBatchWrapper86_f12259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 67) = a (.wire 75 59) * a (.virt 14946) := by
  have c39171 := (publicBatchWrapper86_copies1224 a h).2.2.2.1
  have c39172 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.1
  have c39173 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.1
  have e_630_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_16
  simp only [← c39171, ← c39172, ← c39173] at e_630_16
  have hr := e_630_16
  linear_combination hr

theorem publicBatchWrapper86_f12260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 71) = a (.wire 75 59) * a (.virt 14947) := by
  have c39174 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.1
  have c39175 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.1
  have c39176 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.1
  have e_630_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_17
  simp only [← c39174, ← c39175, ← c39176] at e_630_17
  have hr := e_630_17
  linear_combination hr

theorem publicBatchWrapper86_f12261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 75) = a (.wire 75 59) * a (.virt 14948) := by
  have c39177 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.1
  have c39178 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39179 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_18
  simp only [← c39177, ← c39178, ← c39179] at e_630_18
  have hr := e_630_18
  linear_combination hr

theorem publicBatchWrapper86_f12262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 79) = a (.wire 75 59) * a (.virt 14949) := by
  have c39180 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39181 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39182 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_19
  simp only [← c39180, ← c39181, ← c39182] at e_630_19
  have hr := e_630_19
  linear_combination hr

theorem publicBatchWrapper86_f12263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 3) = a (.wire 75 59) * a (.virt 14951) := by
  have c39183 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39184 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39185 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_0
  simp only [← c39183, ← c39184, ← c39185] at e_631_0
  have hr := e_631_0
  linear_combination hr

theorem publicBatchWrapper86_f12264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 7) = a (.wire 75 59) * a (.virt 14952) := by
  have c39186 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39187 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39188 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_1
  simp only [← c39186, ← c39187, ← c39188] at e_631_1
  have hr := e_631_1
  linear_combination hr

theorem publicBatchWrapper86_f12265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 11) = a (.wire 75 59) * a (.virt 14953) := by
  have c39189 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39190 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39191 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_2
  simp only [← c39189, ← c39190, ← c39191] at e_631_2
  have hr := e_631_2
  linear_combination hr

theorem publicBatchWrapper86_f12266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 15) = a (.wire 75 59) * a (.virt 14954) := by
  have c39192 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39193 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39194 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_3
  simp only [← c39192, ← c39193, ← c39194] at e_631_3
  have hr := e_631_3
  linear_combination hr

theorem publicBatchWrapper86_f12267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 19) = a (.wire 75 59) * a (.virt 14956) := by
  have c39195 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39196 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39197 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_4
  simp only [← c39195, ← c39196, ← c39197] at e_631_4
  have hr := e_631_4
  linear_combination hr

theorem publicBatchWrapper86_f12268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 23) = a (.wire 75 59) * a (.virt 14957) := by
  have c39198 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39199 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39200 := (publicBatchWrapper86_copies1225 a h).1
  have e_631_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_5
  simp only [← c39198, ← c39199, ← c39200] at e_631_5
  have hr := e_631_5
  linear_combination hr

theorem publicBatchWrapper86_f12269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 27) = a (.wire 75 59) * a (.virt 14958) := by
  have c39201 := (publicBatchWrapper86_copies1225 a h).2.1
  have c39202 := (publicBatchWrapper86_copies1225 a h).2.2.1
  have c39203 := (publicBatchWrapper86_copies1225 a h).2.2.2.1
  have e_631_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_6
  simp only [← c39201, ← c39202, ← c39203] at e_631_6
  have hr := e_631_6
  linear_combination hr

theorem publicBatchWrapper86_f12270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 31) = a (.wire 75 59) * a (.virt 14959) := by
  have c39204 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.1
  have c39205 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.1
  have c39206 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.1
  have e_631_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_7
  simp only [← c39204, ← c39205, ← c39206] at e_631_7
  have hr := e_631_7
  linear_combination hr

theorem publicBatchWrapper86_f12271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 35) = a (.wire 75 59) * a (.virt 14961) := by
  have c39207 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.1
  have c39208 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.1
  have c39209 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.1
  have e_631_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_8
  simp only [← c39207, ← c39208, ← c39209] at e_631_8
  have hr := e_631_8
  linear_combination hr

theorem publicBatchWrapper86_f12272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 39) = a (.wire 75 59) * a (.virt 14962) := by
  have c39210 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39211 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39212 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_9
  simp only [← c39210, ← c39211, ← c39212] at e_631_9
  have hr := e_631_9
  linear_combination hr

theorem publicBatchWrapper86_f12273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 43) = a (.wire 75 59) * a (.virt 14963) := by
  have c39213 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39214 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39215 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_10
  simp only [← c39213, ← c39214, ← c39215] at e_631_10
  have hr := e_631_10
  linear_combination hr

theorem publicBatchWrapper86_f12274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 47) = a (.wire 75 59) * a (.virt 14964) := by
  have c39216 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39217 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39218 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_11
  simp only [← c39216, ← c39217, ← c39218] at e_631_11
  have hr := e_631_11
  linear_combination hr

theorem publicBatchWrapper86_f12275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 51) = a (.wire 75 59) * a (.virt 14966) := by
  have c39219 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39220 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39221 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_12
  simp only [← c39219, ← c39220, ← c39221] at e_631_12
  have hr := e_631_12
  linear_combination hr

theorem publicBatchWrapper86_f12276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 55) = a (.wire 75 59) * a (.virt 14967) := by
  have c39222 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39223 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39224 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_13
  simp only [← c39222, ← c39223, ← c39224] at e_631_13
  have hr := e_631_13
  linear_combination hr

theorem publicBatchWrapper86_f12277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 59) = a (.wire 75 59) * a (.virt 14968) := by
  have c39225 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39226 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39227 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_14
  simp only [← c39225, ← c39226, ← c39227] at e_631_14
  have hr := e_631_14
  linear_combination hr

theorem publicBatchWrapper86_f12278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 63) = a (.wire 75 59) * a (.virt 14969) := by
  have c39228 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39229 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39230 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_15
  simp only [← c39228, ← c39229, ← c39230] at e_631_15
  have hr := e_631_15
  linear_combination hr

theorem publicBatchWrapper86_f12279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 67) = a (.wire 77 15) * a (.virt 15011) := by
  have c39231 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39232 := (publicBatchWrapper86_copies1226 a h).1
  have c39233 := (publicBatchWrapper86_copies1226 a h).2.1
  have e_631_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_16
  simp only [← c39231, ← c39232, ← c39233] at e_631_16
  have hr := e_631_16
  linear_combination hr

theorem publicBatchWrapper86_f12280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 71) = a (.wire 77 15) * a (.virt 15012) := by
  have c39234 := (publicBatchWrapper86_copies1226 a h).2.2.1
  have c39235 := (publicBatchWrapper86_copies1226 a h).2.2.2.1
  have c39236 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.1
  have e_631_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_17
  simp only [← c39234, ← c39235, ← c39236] at e_631_17
  have hr := e_631_17
  linear_combination hr

theorem publicBatchWrapper86_f12281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 75) = a (.wire 77 15) * a (.virt 15013) := by
  have c39237 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.1
  have c39238 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.1
  have c39239 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.1
  have e_631_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_18
  simp only [← c39237, ← c39238, ← c39239] at e_631_18
  have hr := e_631_18
  linear_combination hr

theorem publicBatchWrapper86_f12282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 79) = a (.wire 77 15) * a (.virt 15014) := by
  have c39240 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.1
  have c39241 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.1
  have c39242 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_631_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_19
  simp only [← c39240, ← c39241, ← c39242] at e_631_19
  have hr := e_631_19
  linear_combination hr

theorem publicBatchWrapper86_f12283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 3) = a (.wire 77 15) * a (.virt 15016) := by
  have c39243 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39244 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39245 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_0
  simp only [← c39243, ← c39244, ← c39245] at e_632_0
  have hr := e_632_0
  linear_combination hr

theorem publicBatchWrapper86_f12284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 7) = a (.wire 77 15) * a (.virt 15017) := by
  have c39246 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39247 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39248 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_1
  simp only [← c39246, ← c39247, ← c39248] at e_632_1
  have hr := e_632_1
  linear_combination hr

theorem publicBatchWrapper86_f12285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 11) = a (.wire 77 15) * a (.virt 15018) := by
  have c39249 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39250 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39251 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_2
  simp only [← c39249, ← c39250, ← c39251] at e_632_2
  have hr := e_632_2
  linear_combination hr

theorem publicBatchWrapper86_f12286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 15) = a (.wire 77 15) * a (.virt 15019) := by
  have c39252 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39253 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39254 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_3
  simp only [← c39252, ← c39253, ← c39254] at e_632_3
  have hr := e_632_3
  linear_combination hr

theorem publicBatchWrapper86_f12287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 19) = a (.wire 77 15) * a (.virt 15021) := by
  have c39255 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39256 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39257 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_4
  simp only [← c39255, ← c39256, ← c39257] at e_632_4
  have hr := e_632_4
  linear_combination hr

theorem publicBatchWrapper86_f12288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 23) = a (.wire 77 15) * a (.virt 15022) := by
  have c39258 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39259 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39260 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_5
  simp only [← c39258, ← c39259, ← c39260] at e_632_5
  have hr := e_632_5
  linear_combination hr

theorem publicBatchWrapper86_f12289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 27) = a (.wire 77 15) * a (.virt 15023) := by
  have c39261 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39262 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39263 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_632_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_6
  simp only [← c39261, ← c39262, ← c39263] at e_632_6
  have hr := e_632_6
  linear_combination hr

theorem publicBatchWrapper86_f12290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 31) = a (.wire 77 15) * a (.virt 15024) := by
  have c39264 := (publicBatchWrapper86_copies1227 a h).1
  have c39265 := (publicBatchWrapper86_copies1227 a h).2.1
  have c39266 := (publicBatchWrapper86_copies1227 a h).2.2.1
  have e_632_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_7
  simp only [← c39264, ← c39265, ← c39266] at e_632_7
  have hr := e_632_7
  linear_combination hr

theorem publicBatchWrapper86_f12291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 35) = a (.wire 77 15) * a (.virt 15026) := by
  have c39267 := (publicBatchWrapper86_copies1227 a h).2.2.2.1
  have c39268 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.1
  have c39269 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.1
  have e_632_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_8
  simp only [← c39267, ← c39268, ← c39269] at e_632_8
  have hr := e_632_8
  linear_combination hr

theorem publicBatchWrapper86_f12292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 39) = a (.wire 77 15) * a (.virt 15027) := by
  have c39270 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.1
  have c39271 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.1
  have c39272 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.1
  have e_632_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_9
  simp only [← c39270, ← c39271, ← c39272] at e_632_9
  have hr := e_632_9
  linear_combination hr

theorem publicBatchWrapper86_f12293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 43) = a (.wire 77 15) * a (.virt 15028) := by
  have c39273 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.1
  have c39274 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39275 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_10
  simp only [← c39273, ← c39274, ← c39275] at e_632_10
  have hr := e_632_10
  linear_combination hr

theorem publicBatchWrapper86_f12294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 47) = a (.wire 77 15) * a (.virt 15029) := by
  have c39276 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39277 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39278 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_11
  simp only [← c39276, ← c39277, ← c39278] at e_632_11
  have hr := e_632_11
  linear_combination hr

theorem publicBatchWrapper86_f12295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 51) = a (.wire 77 15) * a (.virt 15031) := by
  have c39279 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39280 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39281 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_12
  simp only [← c39279, ← c39280, ← c39281] at e_632_12
  have hr := e_632_12
  linear_combination hr

theorem publicBatchWrapper86_f12296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 55) = a (.wire 77 15) * a (.virt 15032) := by
  have c39282 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39283 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39284 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_13
  simp only [← c39282, ← c39283, ← c39284] at e_632_13
  have hr := e_632_13
  linear_combination hr

theorem publicBatchWrapper86_f12297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 59) = a (.wire 77 15) * a (.virt 15033) := by
  have c39285 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39286 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39287 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_14
  simp only [← c39285, ← c39286, ← c39287] at e_632_14
  have hr := e_632_14
  linear_combination hr

theorem publicBatchWrapper86_f12298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 63) = a (.wire 77 15) * a (.virt 15034) := by
  have c39288 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39289 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39290 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_15
  simp only [← c39288, ← c39289, ← c39290] at e_632_15
  have hr := e_632_15
  linear_combination hr

theorem publicBatchWrapper86_f12299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 67) = a (.wire 77 15) * a (.virt 15036) := by
  have c39291 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39292 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39293 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_16
  simp only [← c39291, ← c39292, ← c39293] at e_632_16
  have hr := e_632_16
  linear_combination hr

theorem publicBatchWrapper86_f12300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 71) = a (.wire 77 15) * a (.virt 15037) := by
  have c39294 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39295 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39296 := (publicBatchWrapper86_copies1228 a h).1
  have e_632_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_17
  simp only [← c39294, ← c39295, ← c39296] at e_632_17
  have hr := e_632_17
  linear_combination hr

theorem publicBatchWrapper86_f12301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 75) = a (.wire 77 15) * a (.virt 15038) := by
  have c39297 := (publicBatchWrapper86_copies1228 a h).2.1
  have c39298 := (publicBatchWrapper86_copies1228 a h).2.2.1
  have c39299 := (publicBatchWrapper86_copies1228 a h).2.2.2.1
  have e_632_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_18
  simp only [← c39297, ← c39298, ← c39299] at e_632_18
  have hr := e_632_18
  linear_combination hr

theorem publicBatchWrapper86_f12302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 79) = a (.wire 77 15) * a (.virt 15039) := by
  have c39300 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.1
  have c39301 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.1
  have c39302 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.1
  have e_632_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_19
  simp only [← c39300, ← c39301, ← c39302] at e_632_19
  have hr := e_632_19
  linear_combination hr

theorem publicBatchWrapper86_f12303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 3) = a (.wire 77 15) * a (.virt 15041) := by
  have c39303 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.1
  have c39304 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.1
  have c39305 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.1
  have e_633_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_0
  simp only [← c39303, ← c39304, ← c39305] at e_633_0
  have hr := e_633_0
  linear_combination hr

theorem publicBatchWrapper86_f12304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 7) = a (.wire 77 15) * a (.virt 15042) := by
  have c39306 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39307 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39308 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_1
  simp only [← c39306, ← c39307, ← c39308] at e_633_1
  have hr := e_633_1
  linear_combination hr

theorem publicBatchWrapper86_f12305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 11) = a (.wire 77 15) * a (.virt 15043) := by
  have c39309 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39310 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39311 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_2
  simp only [← c39309, ← c39310, ← c39311] at e_633_2
  have hr := e_633_2
  linear_combination hr

theorem publicBatchWrapper86_f12306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 15) = a (.wire 77 15) * a (.virt 15044) := by
  have c39312 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39313 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39314 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_3
  simp only [← c39312, ← c39313, ← c39314] at e_633_3
  have hr := e_633_3
  linear_combination hr

theorem publicBatchWrapper86_f12307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 19) = a (.wire 77 15) * a (.virt 15046) := by
  have c39315 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39316 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39317 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_4
  simp only [← c39315, ← c39316, ← c39317] at e_633_4
  have hr := e_633_4
  linear_combination hr

theorem publicBatchWrapper86_f12308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 23) = a (.wire 77 15) * a (.virt 15047) := by
  have c39318 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39319 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39320 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_5
  simp only [← c39318, ← c39319, ← c39320] at e_633_5
  have hr := e_633_5
  linear_combination hr

theorem publicBatchWrapper86_f12309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 27) = a (.wire 77 15) * a (.virt 15048) := by
  have c39321 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39322 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39323 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_6
  simp only [← c39321, ← c39322, ← c39323] at e_633_6
  have hr := e_633_6
  linear_combination hr

theorem publicBatchWrapper86_f12310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 31) = a (.wire 77 15) * a (.virt 15049) := by
  have c39324 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39325 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39326 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_7
  simp only [← c39324, ← c39325, ← c39326] at e_633_7
  have hr := e_633_7
  linear_combination hr

theorem publicBatchWrapper86_f12311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 35) = a (.wire 77 15) * a (.virt 15051) := by
  have c39327 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39328 := (publicBatchWrapper86_copies1229 a h).1
  have c39329 := (publicBatchWrapper86_copies1229 a h).2.1
  have e_633_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_8
  simp only [← c39327, ← c39328, ← c39329] at e_633_8
  have hr := e_633_8
  linear_combination hr

theorem publicBatchWrapper86_f12312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 39) = a (.wire 77 15) * a (.virt 15052) := by
  have c39330 := (publicBatchWrapper86_copies1229 a h).2.2.1
  have c39331 := (publicBatchWrapper86_copies1229 a h).2.2.2.1
  have c39332 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.1
  have e_633_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_9
  simp only [← c39330, ← c39331, ← c39332] at e_633_9
  have hr := e_633_9
  linear_combination hr

theorem publicBatchWrapper86_f12313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 43) = a (.wire 77 15) * a (.virt 15053) := by
  have c39333 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.1
  have c39334 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.1
  have c39335 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.1
  have e_633_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_10
  simp only [← c39333, ← c39334, ← c39335] at e_633_10
  have hr := e_633_10
  linear_combination hr

theorem publicBatchWrapper86_f12314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 47) = a (.wire 77 15) * a (.virt 15054) := by
  have c39336 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.1
  have c39337 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.1
  have c39338 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_633_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_11
  simp only [← c39336, ← c39337, ← c39338] at e_633_11
  have hr := e_633_11
  linear_combination hr

theorem publicBatchWrapper86_f12315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 51) = a (.wire 77 15) * a (.virt 15056) := by
  have c39339 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39340 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39341 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_12
  simp only [← c39339, ← c39340, ← c39341] at e_633_12
  have hr := e_633_12
  linear_combination hr

theorem publicBatchWrapper86_f12316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 55) = a (.wire 77 15) * a (.virt 15057) := by
  have c39342 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39343 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39344 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_13
  simp only [← c39342, ← c39343, ← c39344] at e_633_13
  have hr := e_633_13
  linear_combination hr

theorem publicBatchWrapper86_f12317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 59) = a (.wire 77 15) * a (.virt 15058) := by
  have c39345 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39346 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39347 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_14
  simp only [← c39345, ← c39346, ← c39347] at e_633_14
  have hr := e_633_14
  linear_combination hr

theorem publicBatchWrapper86_f12318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 63) = a (.wire 77 15) * a (.virt 15059) := by
  have c39348 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39349 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39350 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_15
  simp only [← c39348, ← c39349, ← c39350] at e_633_15
  have hr := e_633_15
  linear_combination hr

theorem publicBatchWrapper86_f12319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 67) = a (.wire 77 15) * a (.virt 15061) := by
  have c39351 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39352 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39353 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_16
  simp only [← c39351, ← c39352, ← c39353] at e_633_16
  have hr := e_633_16
  linear_combination hr

theorem publicBatchWrapper86_f12320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 71) = a (.wire 77 15) * a (.virt 15062) := by
  have c39354 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39355 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39356 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_17
  simp only [← c39354, ← c39355, ← c39356] at e_633_17
  have hr := e_633_17
  linear_combination hr

theorem publicBatchWrapper86_f12321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 75) = a (.wire 77 15) * a (.virt 15063) := by
  have c39357 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39358 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39359 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_633_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_18
  simp only [← c39357, ← c39358, ← c39359] at e_633_18
  have hr := e_633_18
  linear_combination hr

theorem publicBatchWrapper86_f12322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 79) = a (.wire 77 15) * a (.virt 15064) := by
  have c39360 := (publicBatchWrapper86_copies1230 a h).1
  have c39361 := (publicBatchWrapper86_copies1230 a h).2.1
  have c39362 := (publicBatchWrapper86_copies1230 a h).2.2.1
  have e_633_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_19
  simp only [← c39360, ← c39361, ← c39362] at e_633_19
  have hr := e_633_19
  linear_combination hr

theorem publicBatchWrapper86_f12323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 3) = a (.wire 77 15) * a (.virt 15066) := by
  have c39363 := (publicBatchWrapper86_copies1230 a h).2.2.2.1
  have c39364 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.1
  have c39365 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.1
  have e_634_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_0
  simp only [← c39363, ← c39364, ← c39365] at e_634_0
  have hr := e_634_0
  linear_combination hr

theorem publicBatchWrapper86_f12324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 7) = a (.wire 77 15) * a (.virt 15067) := by
  have c39366 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.1
  have c39367 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.1
  have c39368 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.1
  have e_634_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_1
  simp only [← c39366, ← c39367, ← c39368] at e_634_1
  have hr := e_634_1
  linear_combination hr

theorem publicBatchWrapper86_f12325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 11) = a (.wire 77 15) * a (.virt 15068) := by
  have c39369 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.1
  have c39370 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39371 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_2
  simp only [← c39369, ← c39370, ← c39371] at e_634_2
  have hr := e_634_2
  linear_combination hr

theorem publicBatchWrapper86_f12326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 15) = a (.wire 77 15) * a (.virt 15069) := by
  have c39372 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39373 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39374 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_3
  simp only [← c39372, ← c39373, ← c39374] at e_634_3
  have hr := e_634_3
  linear_combination hr

theorem publicBatchWrapper86_f12327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 19) = a (.wire 77 15) * a (.virt 15071) := by
  have c39375 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39376 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39377 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_4
  simp only [← c39375, ← c39376, ← c39377] at e_634_4
  have hr := e_634_4
  linear_combination hr

theorem publicBatchWrapper86_f12328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 23) = a (.wire 77 15) * a (.virt 15072) := by
  have c39378 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39379 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39380 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_5
  simp only [← c39378, ← c39379, ← c39380] at e_634_5
  have hr := e_634_5
  linear_combination hr

theorem publicBatchWrapper86_f12329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 27) = a (.wire 77 15) * a (.virt 15073) := by
  have c39381 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39382 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39383 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_6
  simp only [← c39381, ← c39382, ← c39383] at e_634_6
  have hr := e_634_6
  linear_combination hr

theorem publicBatchWrapper86_f12330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 31) = a (.wire 77 15) * a (.virt 15074) := by
  have c39384 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39385 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39386 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_7
  simp only [← c39384, ← c39385, ← c39386] at e_634_7
  have hr := e_634_7
  linear_combination hr

theorem publicBatchWrapper86_f12331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 35) = a (.wire 77 15) * a (.virt 15076) := by
  have c39387 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39388 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39389 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_8
  simp only [← c39387, ← c39388, ← c39389] at e_634_8
  have hr := e_634_8
  linear_combination hr

theorem publicBatchWrapper86_f12332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 39) = a (.wire 77 15) * a (.virt 15077) := by
  have c39390 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39391 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39392 := (publicBatchWrapper86_copies1231 a h).1
  have e_634_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_9
  simp only [← c39390, ← c39391, ← c39392] at e_634_9
  have hr := e_634_9
  linear_combination hr

theorem publicBatchWrapper86_f12333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 43) = a (.wire 77 15) * a (.virt 15078) := by
  have c39393 := (publicBatchWrapper86_copies1231 a h).2.1
  have c39394 := (publicBatchWrapper86_copies1231 a h).2.2.1
  have c39395 := (publicBatchWrapper86_copies1231 a h).2.2.2.1
  have e_634_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_10
  simp only [← c39393, ← c39394, ← c39395] at e_634_10
  have hr := e_634_10
  linear_combination hr

theorem publicBatchWrapper86_f12334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 47) = a (.wire 77 15) * a (.virt 15079) := by
  have c39396 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.1
  have c39397 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.1
  have c39398 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.1
  have e_634_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_11
  simp only [← c39396, ← c39397, ← c39398] at e_634_11
  have hr := e_634_11
  linear_combination hr

theorem publicBatchWrapper86_f12335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 51) = a (.wire 77 15) * a (.virt 15081) := by
  have c39399 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.1
  have c39400 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.1
  have c39401 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.1
  have e_634_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_12
  simp only [← c39399, ← c39400, ← c39401] at e_634_12
  have hr := e_634_12
  linear_combination hr

theorem publicBatchWrapper86_f12336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 55) = a (.wire 77 15) * a (.virt 15082) := by
  have c39402 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39403 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39404 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_13
  simp only [← c39402, ← c39403, ← c39404] at e_634_13
  have hr := e_634_13
  linear_combination hr

theorem publicBatchWrapper86_f12337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 59) = a (.wire 77 15) * a (.virt 15083) := by
  have c39405 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39406 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39407 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_14
  simp only [← c39405, ← c39406, ← c39407] at e_634_14
  have hr := e_634_14
  linear_combination hr

theorem publicBatchWrapper86_f12338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 63) = a (.wire 77 15) * a (.virt 15084) := by
  have c39408 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39409 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39410 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_15
  simp only [← c39408, ← c39409, ← c39410] at e_634_15
  have hr := e_634_15
  linear_combination hr

theorem publicBatchWrapper86_f12339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 67) = a (.wire 77 15) * a (.virt 15086) := by
  have c39411 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39412 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39413 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_16
  simp only [← c39411, ← c39412, ← c39413] at e_634_16
  have hr := e_634_16
  linear_combination hr

theorem publicBatchWrapper86_f12340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 71) = a (.wire 77 15) * a (.virt 15087) := by
  have c39414 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39415 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39416 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_17
  simp only [← c39414, ← c39415, ← c39416] at e_634_17
  have hr := e_634_17
  linear_combination hr

theorem publicBatchWrapper86_f12341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 75) = a (.wire 77 15) * a (.virt 15088) := by
  have c39417 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39418 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39419 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_18
  simp only [← c39417, ← c39418, ← c39419] at e_634_18
  have hr := e_634_18
  linear_combination hr

theorem publicBatchWrapper86_f12342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 79) = a (.wire 77 15) * a (.virt 15089) := by
  have c39420 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39421 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39422 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_19
  simp only [← c39420, ← c39421, ← c39422] at e_634_19
  have hr := e_634_19
  linear_combination hr

theorem publicBatchWrapper86_f12343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 3) = a (.wire 77 15) * a (.virt 15091) := by
  have c39423 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39424 := (publicBatchWrapper86_copies1232 a h).1
  have c39425 := (publicBatchWrapper86_copies1232 a h).2.1
  have e_635_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_0
  simp only [← c39423, ← c39424, ← c39425] at e_635_0
  have hr := e_635_0
  linear_combination hr

theorem publicBatchWrapper86_f12344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 7) = a (.wire 77 15) * a (.virt 15092) := by
  have c39426 := (publicBatchWrapper86_copies1232 a h).2.2.1
  have c39427 := (publicBatchWrapper86_copies1232 a h).2.2.2.1
  have c39428 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.1
  have e_635_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_1
  simp only [← c39426, ← c39427, ← c39428] at e_635_1
  have hr := e_635_1
  linear_combination hr

theorem publicBatchWrapper86_f12345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 11) = a (.wire 77 15) * a (.virt 15093) := by
  have c39429 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.1
  have c39430 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.1
  have c39431 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.1
  have e_635_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_2
  simp only [← c39429, ← c39430, ← c39431] at e_635_2
  have hr := e_635_2
  linear_combination hr

theorem publicBatchWrapper86_f12346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 15) = a (.wire 77 15) * a (.virt 15094) := by
  have c39432 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.1
  have c39433 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.1
  have c39434 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_635_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_3
  simp only [← c39432, ← c39433, ← c39434] at e_635_3
  have hr := e_635_3
  linear_combination hr

theorem publicBatchWrapper86_f12347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 19) = a (.wire 77 15) * a (.virt 15096) := by
  have c39435 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39436 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39437 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_4
  simp only [← c39435, ← c39436, ← c39437] at e_635_4
  have hr := e_635_4
  linear_combination hr

theorem publicBatchWrapper86_f12348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 23) = a (.wire 77 15) * a (.virt 15097) := by
  have c39438 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39439 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39440 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_5
  simp only [← c39438, ← c39439, ← c39440] at e_635_5
  have hr := e_635_5
  linear_combination hr

theorem publicBatchWrapper86_f12349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 27) = a (.wire 77 15) * a (.virt 15098) := by
  have c39441 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39442 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39443 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_6
  simp only [← c39441, ← c39442, ← c39443] at e_635_6
  have hr := e_635_6
  linear_combination hr

theorem publicBatchWrapper86_f12350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 31) = a (.wire 77 15) * a (.virt 15099) := by
  have c39444 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39445 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39446 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_7
  simp only [← c39444, ← c39445, ← c39446] at e_635_7
  have hr := e_635_7
  linear_combination hr

theorem publicBatchWrapper86_f12351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 35) = a (.wire 77 15) * a (.virt 15101) := by
  have c39447 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39448 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39449 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_8
  simp only [← c39447, ← c39448, ← c39449] at e_635_8
  have hr := e_635_8
  linear_combination hr

theorem publicBatchWrapper86_f12352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 39) = a (.wire 77 15) * a (.virt 15102) := by
  have c39450 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39451 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39452 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_9
  simp only [← c39450, ← c39451, ← c39452] at e_635_9
  have hr := e_635_9
  linear_combination hr

theorem publicBatchWrapper86_f12353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 43) = a (.wire 77 15) * a (.virt 15103) := by
  have c39453 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39454 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39455 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_635_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_10
  simp only [← c39453, ← c39454, ← c39455] at e_635_10
  have hr := e_635_10
  linear_combination hr

theorem publicBatchWrapper86_f12354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 47) = a (.wire 77 15) * a (.virt 15104) := by
  have c39456 := (publicBatchWrapper86_copies1233 a h).1
  have c39457 := (publicBatchWrapper86_copies1233 a h).2.1
  have c39458 := (publicBatchWrapper86_copies1233 a h).2.2.1
  have e_635_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_11
  simp only [← c39456, ← c39457, ← c39458] at e_635_11
  have hr := e_635_11
  linear_combination hr

theorem publicBatchWrapper86_f12355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 51) = a (.wire 77 15) * a (.virt 15106) := by
  have c39459 := (publicBatchWrapper86_copies1233 a h).2.2.2.1
  have c39460 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.1
  have c39461 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.1
  have e_635_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_12
  simp only [← c39459, ← c39460, ← c39461] at e_635_12
  have hr := e_635_12
  linear_combination hr

theorem publicBatchWrapper86_f12356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 55) = a (.wire 77 15) * a (.virt 15107) := by
  have c39462 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.1
  have c39463 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.1
  have c39464 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.1
  have e_635_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_13
  simp only [← c39462, ← c39463, ← c39464] at e_635_13
  have hr := e_635_13
  linear_combination hr

theorem publicBatchWrapper86_f12357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 59) = a (.wire 77 15) * a (.virt 15108) := by
  have c39465 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.1
  have c39466 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39467 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_14
  simp only [← c39465, ← c39466, ← c39467] at e_635_14
  have hr := e_635_14
  linear_combination hr

theorem publicBatchWrapper86_f12358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 63) = a (.wire 77 15) * a (.virt 15109) := by
  have c39468 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39469 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39470 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_15
  simp only [← c39468, ← c39469, ← c39470] at e_635_15
  have hr := e_635_15
  linear_combination hr

theorem publicBatchWrapper86_f12359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 67) = a (.wire 77 15) * a (.virt 15111) := by
  have c39471 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39472 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39473 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_16
  simp only [← c39471, ← c39472, ← c39473] at e_635_16
  have hr := e_635_16
  linear_combination hr

theorem publicBatchWrapper86_f12360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 71) = a (.wire 77 15) * a (.virt 15112) := by
  have c39474 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39475 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39476 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_17
  simp only [← c39474, ← c39475, ← c39476] at e_635_17
  have hr := e_635_17
  linear_combination hr

theorem publicBatchWrapper86_f12361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 75) = a (.wire 77 15) * a (.virt 15113) := by
  have c39477 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39478 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39479 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_18
  simp only [← c39477, ← c39478, ← c39479] at e_635_18
  have hr := e_635_18
  linear_combination hr

theorem publicBatchWrapper86_f12362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 79) = a (.wire 77 15) * a (.virt 15114) := by
  have c39480 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39481 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39482 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_19
  simp only [← c39480, ← c39481, ← c39482] at e_635_19
  have hr := e_635_19
  linear_combination hr

theorem publicBatchWrapper86_f12363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 3) = a (.wire 77 15) * a (.virt 15116) := by
  have c39483 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39484 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39485 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_0
  simp only [← c39483, ← c39484, ← c39485] at e_636_0
  have hr := e_636_0
  linear_combination hr

theorem publicBatchWrapper86_f12364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 7) = a (.wire 77 15) * a (.virt 15117) := by
  have c39486 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39487 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39488 := (publicBatchWrapper86_copies1234 a h).1
  have e_636_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_1
  simp only [← c39486, ← c39487, ← c39488] at e_636_1
  have hr := e_636_1
  linear_combination hr

theorem publicBatchWrapper86_f12365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 11) = a (.wire 77 15) * a (.virt 15118) := by
  have c39489 := (publicBatchWrapper86_copies1234 a h).2.1
  have c39490 := (publicBatchWrapper86_copies1234 a h).2.2.1
  have c39491 := (publicBatchWrapper86_copies1234 a h).2.2.2.1
  have e_636_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_2
  simp only [← c39489, ← c39490, ← c39491] at e_636_2
  have hr := e_636_2
  linear_combination hr

theorem publicBatchWrapper86_f12366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 15) = a (.wire 77 15) * a (.virt 15119) := by
  have c39492 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.1
  have c39493 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.1
  have c39494 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.1
  have e_636_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_3
  simp only [← c39492, ← c39493, ← c39494] at e_636_3
  have hr := e_636_3
  linear_combination hr

theorem publicBatchWrapper86_f12367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 19) = a (.wire 77 15) * a (.virt 15121) := by
  have c39495 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.1
  have c39496 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.1
  have c39497 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.1
  have e_636_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_4
  simp only [← c39495, ← c39496, ← c39497] at e_636_4
  have hr := e_636_4
  linear_combination hr

theorem publicBatchWrapper86_f12368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 23) = a (.wire 77 15) * a (.virt 15122) := by
  have c39498 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39499 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39500 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_5
  simp only [← c39498, ← c39499, ← c39500] at e_636_5
  have hr := e_636_5
  linear_combination hr

theorem publicBatchWrapper86_f12369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 27) = a (.wire 77 15) * a (.virt 15123) := by
  have c39501 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39502 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39503 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_6
  simp only [← c39501, ← c39502, ← c39503] at e_636_6
  have hr := e_636_6
  linear_combination hr

theorem publicBatchWrapper86_f12370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 31) = a (.wire 77 15) * a (.virt 15124) := by
  have c39504 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39505 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39506 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_7
  simp only [← c39504, ← c39505, ← c39506] at e_636_7
  have hr := e_636_7
  linear_combination hr

theorem publicBatchWrapper86_f12371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 35) = a (.wire 77 15) * a (.virt 15126) := by
  have c39507 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39508 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39509 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_8
  simp only [← c39507, ← c39508, ← c39509] at e_636_8
  have hr := e_636_8
  linear_combination hr

theorem publicBatchWrapper86_f12372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 39) = a (.wire 77 15) * a (.virt 15127) := by
  have c39510 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39511 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39512 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_9
  simp only [← c39510, ← c39511, ← c39512] at e_636_9
  have hr := e_636_9
  linear_combination hr

theorem publicBatchWrapper86_f12373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 43) = a (.wire 77 15) * a (.virt 15128) := by
  have c39513 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39514 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39515 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_10
  simp only [← c39513, ← c39514, ← c39515] at e_636_10
  have hr := e_636_10
  linear_combination hr

theorem publicBatchWrapper86_f12374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 47) = a (.wire 77 15) * a (.virt 15129) := by
  have c39516 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39517 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39518 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_11
  simp only [← c39516, ← c39517, ← c39518] at e_636_11
  have hr := e_636_11
  linear_combination hr

theorem publicBatchWrapper86_f12375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 51) = a (.wire 77 15) * a (.virt 15131) := by
  have c39519 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39520 := (publicBatchWrapper86_copies1235 a h).1
  have c39521 := (publicBatchWrapper86_copies1235 a h).2.1
  have e_636_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_12
  simp only [← c39519, ← c39520, ← c39521] at e_636_12
  have hr := e_636_12
  linear_combination hr

theorem publicBatchWrapper86_f12376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 55) = a (.wire 77 15) * a (.virt 15132) := by
  have c39522 := (publicBatchWrapper86_copies1235 a h).2.2.1
  have c39523 := (publicBatchWrapper86_copies1235 a h).2.2.2.1
  have c39524 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.1
  have e_636_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_13
  simp only [← c39522, ← c39523, ← c39524] at e_636_13
  have hr := e_636_13
  linear_combination hr

theorem publicBatchWrapper86_f12377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 59) = a (.wire 77 15) * a (.virt 15133) := by
  have c39525 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.1
  have c39526 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.1
  have c39527 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.1
  have e_636_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_14
  simp only [← c39525, ← c39526, ← c39527] at e_636_14
  have hr := e_636_14
  linear_combination hr

theorem publicBatchWrapper86_f12378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 63) = a (.wire 77 15) * a (.virt 15134) := by
  have c39528 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.1
  have c39529 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.1
  have c39530 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_636_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_15
  simp only [← c39528, ← c39529, ← c39530] at e_636_15
  have hr := e_636_15
  linear_combination hr

theorem publicBatchWrapper86_f12379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 67) = a (.wire 77 15) * a (.virt 15136) := by
  have c39531 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39532 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39533 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_16
  simp only [← c39531, ← c39532, ← c39533] at e_636_16
  have hr := e_636_16
  linear_combination hr

theorem publicBatchWrapper86_f12380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 71) = a (.wire 77 15) * a (.virt 15137) := by
  have c39534 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39535 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39536 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_17
  simp only [← c39534, ← c39535, ← c39536] at e_636_17
  have hr := e_636_17
  linear_combination hr

theorem publicBatchWrapper86_f12381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 75) = a (.wire 77 15) * a (.virt 15138) := by
  have c39537 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39538 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39539 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_18
  simp only [← c39537, ← c39538, ← c39539] at e_636_18
  have hr := e_636_18
  linear_combination hr

theorem publicBatchWrapper86_f12382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 79) = a (.wire 77 15) * a (.virt 15139) := by
  have c39540 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39541 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39542 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_19
  simp only [← c39540, ← c39541, ← c39542] at e_636_19
  have hr := e_636_19
  linear_combination hr

theorem publicBatchWrapper86_f12383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 3) = a (.wire 77 15) * a (.virt 15141) := by
  have c39543 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39544 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39545 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_0
  simp only [← c39543, ← c39544, ← c39545] at e_637_0
  have hr := e_637_0
  linear_combination hr

theorem publicBatchWrapper86_f12384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 7) = a (.wire 77 15) * a (.virt 15142) := by
  have c39546 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39547 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39548 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_1
  simp only [← c39546, ← c39547, ← c39548] at e_637_1
  have hr := e_637_1
  linear_combination hr

theorem publicBatchWrapper86_f12385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 11) = a (.wire 77 15) * a (.virt 15143) := by
  have c39549 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39550 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39551 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_637_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_2
  simp only [← c39549, ← c39550, ← c39551] at e_637_2
  have hr := e_637_2
  linear_combination hr

theorem publicBatchWrapper86_f12386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 15) = a (.wire 77 15) * a (.virt 15144) := by
  have c39552 := (publicBatchWrapper86_copies1236 a h).1
  have c39553 := (publicBatchWrapper86_copies1236 a h).2.1
  have c39554 := (publicBatchWrapper86_copies1236 a h).2.2.1
  have e_637_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_3
  simp only [← c39552, ← c39553, ← c39554] at e_637_3
  have hr := e_637_3
  linear_combination hr

theorem publicBatchWrapper86_f12387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 19) = a (.wire 77 15) * a (.virt 15146) := by
  have c39555 := (publicBatchWrapper86_copies1236 a h).2.2.2.1
  have c39556 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.1
  have c39557 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.1
  have e_637_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_4
  simp only [← c39555, ← c39556, ← c39557] at e_637_4
  have hr := e_637_4
  linear_combination hr

theorem publicBatchWrapper86_f12388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 23) = a (.wire 77 15) * a (.virt 15147) := by
  have c39558 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.1
  have c39559 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.1
  have c39560 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.1
  have e_637_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_5
  simp only [← c39558, ← c39559, ← c39560] at e_637_5
  have hr := e_637_5
  linear_combination hr

theorem publicBatchWrapper86_f12389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 27) = a (.wire 77 15) * a (.virt 15148) := by
  have c39561 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.1
  have c39562 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39563 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_6
  simp only [← c39561, ← c39562, ← c39563] at e_637_6
  have hr := e_637_6
  linear_combination hr

theorem publicBatchWrapper86_f12390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 31) = a (.wire 77 15) * a (.virt 15149) := by
  have c39564 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39565 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39566 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_7
  simp only [← c39564, ← c39565, ← c39566] at e_637_7
  have hr := e_637_7
  linear_combination hr

theorem publicBatchWrapper86_f12391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 35) = a (.wire 77 15) * a (.virt 15151) := by
  have c39567 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39568 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39569 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_8
  simp only [← c39567, ← c39568, ← c39569] at e_637_8
  have hr := e_637_8
  linear_combination hr

theorem publicBatchWrapper86_f12392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 39) = a (.wire 77 15) * a (.virt 15152) := by
  have c39570 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39571 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39572 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_9
  simp only [← c39570, ← c39571, ← c39572] at e_637_9
  have hr := e_637_9
  linear_combination hr

theorem publicBatchWrapper86_f12393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 43) = a (.wire 77 15) * a (.virt 15153) := by
  have c39573 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39574 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39575 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_10
  simp only [← c39573, ← c39574, ← c39575] at e_637_10
  have hr := e_637_10
  linear_combination hr

theorem publicBatchWrapper86_f12394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 47) = a (.wire 77 15) * a (.virt 15154) := by
  have c39576 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39577 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39578 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_11
  simp only [← c39576, ← c39577, ← c39578] at e_637_11
  have hr := e_637_11
  linear_combination hr

theorem publicBatchWrapper86_f12395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 51) = a (.wire 77 15) * a (.virt 15156) := by
  have c39579 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39580 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39581 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_12
  simp only [← c39579, ← c39580, ← c39581] at e_637_12
  have hr := e_637_12
  linear_combination hr

theorem publicBatchWrapper86_f12396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 55) = a (.wire 77 15) * a (.virt 15157) := by
  have c39582 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39583 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39584 := (publicBatchWrapper86_copies1237 a h).1
  have e_637_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_13
  simp only [← c39582, ← c39583, ← c39584] at e_637_13
  have hr := e_637_13
  linear_combination hr

theorem publicBatchWrapper86_f12397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 59) = a (.wire 77 15) * a (.virt 15158) := by
  have c39585 := (publicBatchWrapper86_copies1237 a h).2.1
  have c39586 := (publicBatchWrapper86_copies1237 a h).2.2.1
  have c39587 := (publicBatchWrapper86_copies1237 a h).2.2.2.1
  have e_637_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_14
  simp only [← c39585, ← c39586, ← c39587] at e_637_14
  have hr := e_637_14
  linear_combination hr

theorem publicBatchWrapper86_f12398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 63) = a (.wire 77 15) * a (.virt 15159) := by
  have c39588 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.1
  have c39589 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.1
  have c39590 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.1
  have e_637_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_15
  simp only [← c39588, ← c39589, ← c39590] at e_637_15
  have hr := e_637_15
  linear_combination hr

theorem publicBatchWrapper86_f12399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 67) = a (.wire 77 15) * a (.virt 15161) := by
  have c39591 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.1
  have c39592 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.1
  have c39593 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.1
  have e_637_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_16
  simp only [← c39591, ← c39592, ← c39593] at e_637_16
  have hr := e_637_16
  linear_combination hr

theorem publicBatchWrapper86_f12400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 71) = a (.wire 77 15) * a (.virt 15162) := by
  have c39594 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39595 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39596 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_17
  simp only [← c39594, ← c39595, ← c39596] at e_637_17
  have hr := e_637_17
  linear_combination hr

theorem publicBatchWrapper86_f12401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 75) = a (.wire 77 15) * a (.virt 15163) := by
  have c39597 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39598 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39599 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_18
  simp only [← c39597, ← c39598, ← c39599] at e_637_18
  have hr := e_637_18
  linear_combination hr

theorem publicBatchWrapper86_f12402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 79) = a (.wire 77 15) * a (.virt 15164) := by
  have c39600 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39601 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39602 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_19
  simp only [← c39600, ← c39601, ← c39602] at e_637_19
  have hr := e_637_19
  linear_combination hr

theorem publicBatchWrapper86_f12403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 3) = a (.wire 77 15) * a (.virt 15166) := by
  have c39603 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39604 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39605 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_0
  simp only [← c39603, ← c39604, ← c39605] at e_638_0
  have hr := e_638_0
  linear_combination hr

theorem publicBatchWrapper86_f12404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 7) = a (.wire 77 15) * a (.virt 15167) := by
  have c39606 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39607 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39608 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_1
  simp only [← c39606, ← c39607, ← c39608] at e_638_1
  have hr := e_638_1
  linear_combination hr

theorem publicBatchWrapper86_f12405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 11) = a (.wire 77 15) * a (.virt 15168) := by
  have c39609 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39610 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39611 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_2
  simp only [← c39609, ← c39610, ← c39611] at e_638_2
  have hr := e_638_2
  linear_combination hr

theorem publicBatchWrapper86_f12406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 15) = a (.wire 77 15) * a (.virt 15169) := by
  have c39612 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39613 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39614 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_3
  simp only [← c39612, ← c39613, ← c39614] at e_638_3
  have hr := e_638_3
  linear_combination hr

theorem publicBatchWrapper86_f12407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 19) = a (.wire 77 51) * a (.virt 15211) := by
  have c39615 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39616 := (publicBatchWrapper86_copies1238 a h).1
  have c39617 := (publicBatchWrapper86_copies1238 a h).2.1
  have e_638_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_4
  simp only [← c39615, ← c39616, ← c39617] at e_638_4
  have hr := e_638_4
  linear_combination hr

theorem publicBatchWrapper86_f12408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 23) = a (.wire 77 51) * a (.virt 15212) := by
  have c39618 := (publicBatchWrapper86_copies1238 a h).2.2.1
  have c39619 := (publicBatchWrapper86_copies1238 a h).2.2.2.1
  have c39620 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.1
  have e_638_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_5
  simp only [← c39618, ← c39619, ← c39620] at e_638_5
  have hr := e_638_5
  linear_combination hr

theorem publicBatchWrapper86_f12409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 27) = a (.wire 77 51) * a (.virt 15213) := by
  have c39621 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.1
  have c39622 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.1
  have c39623 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.1
  have e_638_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_6
  simp only [← c39621, ← c39622, ← c39623] at e_638_6
  have hr := e_638_6
  linear_combination hr

theorem publicBatchWrapper86_f12410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 31) = a (.wire 77 51) * a (.virt 15214) := by
  have c39624 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.1
  have c39625 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.1
  have c39626 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_638_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_7
  simp only [← c39624, ← c39625, ← c39626] at e_638_7
  have hr := e_638_7
  linear_combination hr

theorem publicBatchWrapper86_f12411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 35) = a (.wire 77 51) * a (.virt 15216) := by
  have c39627 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39628 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39629 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_8
  simp only [← c39627, ← c39628, ← c39629] at e_638_8
  have hr := e_638_8
  linear_combination hr

theorem publicBatchWrapper86_f12412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 39) = a (.wire 77 51) * a (.virt 15217) := by
  have c39630 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39631 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39632 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_9
  simp only [← c39630, ← c39631, ← c39632] at e_638_9
  have hr := e_638_9
  linear_combination hr

theorem publicBatchWrapper86_f12413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 43) = a (.wire 77 51) * a (.virt 15218) := by
  have c39633 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39634 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39635 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_10
  simp only [← c39633, ← c39634, ← c39635] at e_638_10
  have hr := e_638_10
  linear_combination hr

theorem publicBatchWrapper86_f12414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 47) = a (.wire 77 51) * a (.virt 15219) := by
  have c39636 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39637 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39638 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_11
  simp only [← c39636, ← c39637, ← c39638] at e_638_11
  have hr := e_638_11
  linear_combination hr

theorem publicBatchWrapper86_f12415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 51) = a (.wire 77 51) * a (.virt 15221) := by
  have c39639 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39640 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39641 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_12
  simp only [← c39639, ← c39640, ← c39641] at e_638_12
  have hr := e_638_12
  linear_combination hr

theorem publicBatchWrapper86_f12416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 55) = a (.wire 77 51) * a (.virt 15222) := by
  have c39642 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39643 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39644 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_13
  simp only [← c39642, ← c39643, ← c39644] at e_638_13
  have hr := e_638_13
  linear_combination hr

theorem publicBatchWrapper86_f12417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 59) = a (.wire 77 51) * a (.virt 15223) := by
  have c39645 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39646 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39647 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_638_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_14
  simp only [← c39645, ← c39646, ← c39647] at e_638_14
  have hr := e_638_14
  linear_combination hr

theorem publicBatchWrapper86_f12418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 63) = a (.wire 77 51) * a (.virt 15224) := by
  have c39648 := (publicBatchWrapper86_copies1239 a h).1
  have c39649 := (publicBatchWrapper86_copies1239 a h).2.1
  have c39650 := (publicBatchWrapper86_copies1239 a h).2.2.1
  have e_638_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_15
  simp only [← c39648, ← c39649, ← c39650] at e_638_15
  have hr := e_638_15
  linear_combination hr

theorem publicBatchWrapper86_f12419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 67) = a (.wire 77 51) * a (.virt 15226) := by
  have c39651 := (publicBatchWrapper86_copies1239 a h).2.2.2.1
  have c39652 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.1
  have c39653 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.1
  have e_638_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_16
  simp only [← c39651, ← c39652, ← c39653] at e_638_16
  have hr := e_638_16
  linear_combination hr

theorem publicBatchWrapper86_f12420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 71) = a (.wire 77 51) * a (.virt 15227) := by
  have c39654 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.1
  have c39655 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.1
  have c39656 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.1
  have e_638_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_17
  simp only [← c39654, ← c39655, ← c39656] at e_638_17
  have hr := e_638_17
  linear_combination hr

theorem publicBatchWrapper86_f12421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 75) = a (.wire 77 51) * a (.virt 15228) := by
  have c39657 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.1
  have c39658 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39659 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_18
  simp only [← c39657, ← c39658, ← c39659] at e_638_18
  have hr := e_638_18
  linear_combination hr

theorem publicBatchWrapper86_f12422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 79) = a (.wire 77 51) * a (.virt 15229) := by
  have c39660 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39661 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39662 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_19
  simp only [← c39660, ← c39661, ← c39662] at e_638_19
  have hr := e_638_19
  linear_combination hr

theorem publicBatchWrapper86_f12423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 3) = a (.wire 77 51) * a (.virt 15231) := by
  have c39663 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39664 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39665 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_0
  simp only [← c39663, ← c39664, ← c39665] at e_639_0
  have hr := e_639_0
  linear_combination hr

theorem publicBatchWrapper86_f12424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 7) = a (.wire 77 51) * a (.virt 15232) := by
  have c39666 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39667 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39668 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_1
  simp only [← c39666, ← c39667, ← c39668] at e_639_1
  have hr := e_639_1
  linear_combination hr

theorem publicBatchWrapper86_f12425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 11) = a (.wire 77 51) * a (.virt 15233) := by
  have c39669 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39670 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39671 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_2
  simp only [← c39669, ← c39670, ← c39671] at e_639_2
  have hr := e_639_2
  linear_combination hr

theorem publicBatchWrapper86_f12426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 15) = a (.wire 77 51) * a (.virt 15234) := by
  have c39672 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39673 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39674 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_3
  simp only [← c39672, ← c39673, ← c39674] at e_639_3
  have hr := e_639_3
  linear_combination hr

theorem publicBatchWrapper86_f12427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 19) = a (.wire 77 51) * a (.virt 15236) := by
  have c39675 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39676 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39677 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_4
  simp only [← c39675, ← c39676, ← c39677] at e_639_4
  have hr := e_639_4
  linear_combination hr

theorem publicBatchWrapper86_f12428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 23) = a (.wire 77 51) * a (.virt 15237) := by
  have c39678 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39679 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39680 := (publicBatchWrapper86_copies1240 a h).1
  have e_639_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_5
  simp only [← c39678, ← c39679, ← c39680] at e_639_5
  have hr := e_639_5
  linear_combination hr

theorem publicBatchWrapper86_f12429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 27) = a (.wire 77 51) * a (.virt 15238) := by
  have c39681 := (publicBatchWrapper86_copies1240 a h).2.1
  have c39682 := (publicBatchWrapper86_copies1240 a h).2.2.1
  have c39683 := (publicBatchWrapper86_copies1240 a h).2.2.2.1
  have e_639_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_6
  simp only [← c39681, ← c39682, ← c39683] at e_639_6
  have hr := e_639_6
  linear_combination hr

theorem publicBatchWrapper86_f12430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 31) = a (.wire 77 51) * a (.virt 15239) := by
  have c39684 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.1
  have c39685 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.1
  have c39686 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.1
  have e_639_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_7
  simp only [← c39684, ← c39685, ← c39686] at e_639_7
  have hr := e_639_7
  linear_combination hr

theorem publicBatchWrapper86_f12431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 35) = a (.wire 77 51) * a (.virt 15241) := by
  have c39687 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.1
  have c39688 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.1
  have c39689 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.1
  have e_639_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_8
  simp only [← c39687, ← c39688, ← c39689] at e_639_8
  have hr := e_639_8
  linear_combination hr

theorem publicBatchWrapper86_f12432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 39) = a (.wire 77 51) * a (.virt 15242) := by
  have c39690 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39691 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39692 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_9
  simp only [← c39690, ← c39691, ← c39692] at e_639_9
  have hr := e_639_9
  linear_combination hr

theorem publicBatchWrapper86_f12433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 43) = a (.wire 77 51) * a (.virt 15243) := by
  have c39693 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39694 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39695 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_10
  simp only [← c39693, ← c39694, ← c39695] at e_639_10
  have hr := e_639_10
  linear_combination hr

theorem publicBatchWrapper86_f12434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 47) = a (.wire 77 51) * a (.virt 15244) := by
  have c39696 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39697 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39698 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_11
  simp only [← c39696, ← c39697, ← c39698] at e_639_11
  have hr := e_639_11
  linear_combination hr

theorem publicBatchWrapper86_f12435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 51) = a (.wire 77 51) * a (.virt 15246) := by
  have c39699 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39700 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39701 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_12
  simp only [← c39699, ← c39700, ← c39701] at e_639_12
  have hr := e_639_12
  linear_combination hr

theorem publicBatchWrapper86_f12436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 55) = a (.wire 77 51) * a (.virt 15247) := by
  have c39702 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39703 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39704 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_13
  simp only [← c39702, ← c39703, ← c39704] at e_639_13
  have hr := e_639_13
  linear_combination hr

theorem publicBatchWrapper86_f12437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 59) = a (.wire 77 51) * a (.virt 15248) := by
  have c39705 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39706 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39707 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_14
  simp only [← c39705, ← c39706, ← c39707] at e_639_14
  have hr := e_639_14
  linear_combination hr

theorem publicBatchWrapper86_f12438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 63) = a (.wire 77 51) * a (.virt 15249) := by
  have c39708 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39709 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39710 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_15
  simp only [← c39708, ← c39709, ← c39710] at e_639_15
  have hr := e_639_15
  linear_combination hr

theorem publicBatchWrapper86_f12439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 67) = a (.wire 77 51) * a (.virt 15251) := by
  have c39711 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39712 := (publicBatchWrapper86_copies1241 a h).1
  have c39713 := (publicBatchWrapper86_copies1241 a h).2.1
  have e_639_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_16
  simp only [← c39711, ← c39712, ← c39713] at e_639_16
  have hr := e_639_16
  linear_combination hr

theorem publicBatchWrapper86_f12440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 71) = a (.wire 77 51) * a (.virt 15252) := by
  have c39714 := (publicBatchWrapper86_copies1241 a h).2.2.1
  have c39715 := (publicBatchWrapper86_copies1241 a h).2.2.2.1
  have c39716 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.1
  have e_639_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_17
  simp only [← c39714, ← c39715, ← c39716] at e_639_17
  have hr := e_639_17
  linear_combination hr

theorem publicBatchWrapper86_f12441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 75) = a (.wire 77 51) * a (.virt 15253) := by
  have c39717 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.1
  have c39718 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.1
  have c39719 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.1
  have e_639_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_18
  simp only [← c39717, ← c39718, ← c39719] at e_639_18
  have hr := e_639_18
  linear_combination hr

theorem publicBatchWrapper86_f12442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 79) = a (.wire 77 51) * a (.virt 15254) := by
  have c39720 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.1
  have c39721 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.1
  have c39722 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_639_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_19
  simp only [← c39720, ← c39721, ← c39722] at e_639_19
  have hr := e_639_19
  linear_combination hr

theorem publicBatchWrapper86_f12443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 3) = a (.wire 77 51) * a (.virt 15256) := by
  have c39723 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39724 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39725 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_0
  simp only [← c39723, ← c39724, ← c39725] at e_640_0
  have hr := e_640_0
  linear_combination hr

theorem publicBatchWrapper86_f12444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 7) = a (.wire 77 51) * a (.virt 15257) := by
  have c39726 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39727 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39728 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_1
  simp only [← c39726, ← c39727, ← c39728] at e_640_1
  have hr := e_640_1
  linear_combination hr

theorem publicBatchWrapper86_f12445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 11) = a (.wire 77 51) * a (.virt 15258) := by
  have c39729 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39730 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39731 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_2
  simp only [← c39729, ← c39730, ← c39731] at e_640_2
  have hr := e_640_2
  linear_combination hr

theorem publicBatchWrapper86_f12446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 15) = a (.wire 77 51) * a (.virt 15259) := by
  have c39732 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39733 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39734 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_3
  simp only [← c39732, ← c39733, ← c39734] at e_640_3
  have hr := e_640_3
  linear_combination hr

theorem publicBatchWrapper86_f12447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 19) = a (.wire 77 51) * a (.virt 15261) := by
  have c39735 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39736 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39737 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_4
  simp only [← c39735, ← c39736, ← c39737] at e_640_4
  have hr := e_640_4
  linear_combination hr

theorem publicBatchWrapper86_f12448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 23) = a (.wire 77 51) * a (.virt 15262) := by
  have c39738 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39739 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39740 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_5
  simp only [← c39738, ← c39739, ← c39740] at e_640_5
  have hr := e_640_5
  linear_combination hr

theorem publicBatchWrapper86_f12449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 27) = a (.wire 77 51) * a (.virt 15263) := by
  have c39741 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39742 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39743 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_640_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_6
  simp only [← c39741, ← c39742, ← c39743] at e_640_6
  have hr := e_640_6
  linear_combination hr

theorem publicBatchWrapper86_f12450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 31) = a (.wire 77 51) * a (.virt 15264) := by
  have c39744 := (publicBatchWrapper86_copies1242 a h).1
  have c39745 := (publicBatchWrapper86_copies1242 a h).2.1
  have c39746 := (publicBatchWrapper86_copies1242 a h).2.2.1
  have e_640_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_7
  simp only [← c39744, ← c39745, ← c39746] at e_640_7
  have hr := e_640_7
  linear_combination hr

theorem publicBatchWrapper86_f12451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 35) = a (.wire 77 51) * a (.virt 15266) := by
  have c39747 := (publicBatchWrapper86_copies1242 a h).2.2.2.1
  have c39748 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.1
  have c39749 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.1
  have e_640_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_8
  simp only [← c39747, ← c39748, ← c39749] at e_640_8
  have hr := e_640_8
  linear_combination hr

theorem publicBatchWrapper86_f12452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 39) = a (.wire 77 51) * a (.virt 15267) := by
  have c39750 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.1
  have c39751 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.1
  have c39752 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.1
  have e_640_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_9
  simp only [← c39750, ← c39751, ← c39752] at e_640_9
  have hr := e_640_9
  linear_combination hr

theorem publicBatchWrapper86_f12453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 43) = a (.wire 77 51) * a (.virt 15268) := by
  have c39753 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.1
  have c39754 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39755 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_10
  simp only [← c39753, ← c39754, ← c39755] at e_640_10
  have hr := e_640_10
  linear_combination hr

theorem publicBatchWrapper86_f12454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 47) = a (.wire 77 51) * a (.virt 15269) := by
  have c39756 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39757 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39758 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_11
  simp only [← c39756, ← c39757, ← c39758] at e_640_11
  have hr := e_640_11
  linear_combination hr

theorem publicBatchWrapper86_f12455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 51) = a (.wire 77 51) * a (.virt 15271) := by
  have c39759 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39760 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39761 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_12
  simp only [← c39759, ← c39760, ← c39761] at e_640_12
  have hr := e_640_12
  linear_combination hr

theorem publicBatchWrapper86_f12456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 55) = a (.wire 77 51) * a (.virt 15272) := by
  have c39762 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39763 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39764 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_13
  simp only [← c39762, ← c39763, ← c39764] at e_640_13
  have hr := e_640_13
  linear_combination hr

theorem publicBatchWrapper86_f12457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 59) = a (.wire 77 51) * a (.virt 15273) := by
  have c39765 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39766 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39767 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_14
  simp only [← c39765, ← c39766, ← c39767] at e_640_14
  have hr := e_640_14
  linear_combination hr

theorem publicBatchWrapper86_f12458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 63) = a (.wire 77 51) * a (.virt 15274) := by
  have c39768 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39769 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39770 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_15
  simp only [← c39768, ← c39769, ← c39770] at e_640_15
  have hr := e_640_15
  linear_combination hr

theorem publicBatchWrapper86_f12459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 67) = a (.wire 77 51) * a (.virt 15276) := by
  have c39771 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39772 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39773 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_16
  simp only [← c39771, ← c39772, ← c39773] at e_640_16
  have hr := e_640_16
  linear_combination hr

theorem publicBatchWrapper86_f12460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 71) = a (.wire 77 51) * a (.virt 15277) := by
  have c39774 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39775 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39776 := (publicBatchWrapper86_copies1243 a h).1
  have e_640_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_17
  simp only [← c39774, ← c39775, ← c39776] at e_640_17
  have hr := e_640_17
  linear_combination hr

theorem publicBatchWrapper86_f12461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 75) = a (.wire 77 51) * a (.virt 15278) := by
  have c39777 := (publicBatchWrapper86_copies1243 a h).2.1
  have c39778 := (publicBatchWrapper86_copies1243 a h).2.2.1
  have c39779 := (publicBatchWrapper86_copies1243 a h).2.2.2.1
  have e_640_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_18
  simp only [← c39777, ← c39778, ← c39779] at e_640_18
  have hr := e_640_18
  linear_combination hr

theorem publicBatchWrapper86_f12462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 79) = a (.wire 77 51) * a (.virt 15279) := by
  have c39780 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.1
  have c39781 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.1
  have c39782 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.1
  have e_640_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_19
  simp only [← c39780, ← c39781, ← c39782] at e_640_19
  have hr := e_640_19
  linear_combination hr

theorem publicBatchWrapper86_f12463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 3) = a (.wire 77 51) * a (.virt 15281) := by
  have c39783 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.1
  have c39784 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.1
  have c39785 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.1
  have e_641_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_0
  simp only [← c39783, ← c39784, ← c39785] at e_641_0
  have hr := e_641_0
  linear_combination hr

theorem publicBatchWrapper86_f12464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 7) = a (.wire 77 51) * a (.virt 15282) := by
  have c39786 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39787 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39788 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_1
  simp only [← c39786, ← c39787, ← c39788] at e_641_1
  have hr := e_641_1
  linear_combination hr

theorem publicBatchWrapper86_f12465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 11) = a (.wire 77 51) * a (.virt 15283) := by
  have c39789 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39790 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39791 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_2
  simp only [← c39789, ← c39790, ← c39791] at e_641_2
  have hr := e_641_2
  linear_combination hr

theorem publicBatchWrapper86_f12466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 15) = a (.wire 77 51) * a (.virt 15284) := by
  have c39792 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39793 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39794 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_3
  simp only [← c39792, ← c39793, ← c39794] at e_641_3
  have hr := e_641_3
  linear_combination hr

theorem publicBatchWrapper86_f12467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 19) = a (.wire 77 51) * a (.virt 15286) := by
  have c39795 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39796 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39797 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_4
  simp only [← c39795, ← c39796, ← c39797] at e_641_4
  have hr := e_641_4
  linear_combination hr

theorem publicBatchWrapper86_f12468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 23) = a (.wire 77 51) * a (.virt 15287) := by
  have c39798 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39799 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39800 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_5
  simp only [← c39798, ← c39799, ← c39800] at e_641_5
  have hr := e_641_5
  linear_combination hr

theorem publicBatchWrapper86_f12469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 27) = a (.wire 77 51) * a (.virt 15288) := by
  have c39801 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39802 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39803 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_6
  simp only [← c39801, ← c39802, ← c39803] at e_641_6
  have hr := e_641_6
  linear_combination hr

theorem publicBatchWrapper86_f12470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 31) = a (.wire 77 51) * a (.virt 15289) := by
  have c39804 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39805 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39806 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_7
  simp only [← c39804, ← c39805, ← c39806] at e_641_7
  have hr := e_641_7
  linear_combination hr

theorem publicBatchWrapper86_f12471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 35) = a (.wire 77 51) * a (.virt 15291) := by
  have c39807 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39808 := (publicBatchWrapper86_copies1244 a h).1
  have c39809 := (publicBatchWrapper86_copies1244 a h).2.1
  have e_641_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_8
  simp only [← c39807, ← c39808, ← c39809] at e_641_8
  have hr := e_641_8
  linear_combination hr

theorem publicBatchWrapper86_f12472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 39) = a (.wire 77 51) * a (.virt 15292) := by
  have c39810 := (publicBatchWrapper86_copies1244 a h).2.2.1
  have c39811 := (publicBatchWrapper86_copies1244 a h).2.2.2.1
  have c39812 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.1
  have e_641_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_9
  simp only [← c39810, ← c39811, ← c39812] at e_641_9
  have hr := e_641_9
  linear_combination hr

theorem publicBatchWrapper86_f12473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 43) = a (.wire 77 51) * a (.virt 15293) := by
  have c39813 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.1
  have c39814 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.1
  have c39815 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.1
  have e_641_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_10
  simp only [← c39813, ← c39814, ← c39815] at e_641_10
  have hr := e_641_10
  linear_combination hr

theorem publicBatchWrapper86_f12474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 47) = a (.wire 77 51) * a (.virt 15294) := by
  have c39816 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.1
  have c39817 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.1
  have c39818 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_641_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_11
  simp only [← c39816, ← c39817, ← c39818] at e_641_11
  have hr := e_641_11
  linear_combination hr

theorem publicBatchWrapper86_f12475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 51) = a (.wire 77 51) * a (.virt 15296) := by
  have c39819 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39820 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39821 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_12
  simp only [← c39819, ← c39820, ← c39821] at e_641_12
  have hr := e_641_12
  linear_combination hr

theorem publicBatchWrapper86_f12476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 55) = a (.wire 77 51) * a (.virt 15297) := by
  have c39822 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39823 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39824 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_13
  simp only [← c39822, ← c39823, ← c39824] at e_641_13
  have hr := e_641_13
  linear_combination hr

theorem publicBatchWrapper86_f12477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 59) = a (.wire 77 51) * a (.virt 15298) := by
  have c39825 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39826 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39827 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_14
  simp only [← c39825, ← c39826, ← c39827] at e_641_14
  have hr := e_641_14
  linear_combination hr

theorem publicBatchWrapper86_f12478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 63) = a (.wire 77 51) * a (.virt 15299) := by
  have c39828 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39829 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39830 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_15
  simp only [← c39828, ← c39829, ← c39830] at e_641_15
  have hr := e_641_15
  linear_combination hr

theorem publicBatchWrapper86_f12479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 67) = a (.wire 77 51) * a (.virt 15301) := by
  have c39831 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39832 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39833 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_16
  simp only [← c39831, ← c39832, ← c39833] at e_641_16
  have hr := e_641_16
  linear_combination hr

theorem publicBatchWrapper86_f12480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 71) = a (.wire 77 51) * a (.virt 15302) := by
  have c39834 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39835 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39836 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_17
  simp only [← c39834, ← c39835, ← c39836] at e_641_17
  have hr := e_641_17
  linear_combination hr

theorem publicBatchWrapper86_f12481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 75) = a (.wire 77 51) * a (.virt 15303) := by
  have c39837 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39838 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39839 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_641_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_18
  simp only [← c39837, ← c39838, ← c39839] at e_641_18
  have hr := e_641_18
  linear_combination hr

theorem publicBatchWrapper86_f12482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 79) = a (.wire 77 51) * a (.virt 15304) := by
  have c39840 := (publicBatchWrapper86_copies1245 a h).1
  have c39841 := (publicBatchWrapper86_copies1245 a h).2.1
  have c39842 := (publicBatchWrapper86_copies1245 a h).2.2.1
  have e_641_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_19
  simp only [← c39840, ← c39841, ← c39842] at e_641_19
  have hr := e_641_19
  linear_combination hr

theorem publicBatchWrapper86_f12483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 3) = a (.wire 77 51) * a (.virt 15306) := by
  have c39843 := (publicBatchWrapper86_copies1245 a h).2.2.2.1
  have c39844 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.1
  have c39845 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.1
  have e_642_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_0
  simp only [← c39843, ← c39844, ← c39845] at e_642_0
  have hr := e_642_0
  linear_combination hr

theorem publicBatchWrapper86_f12484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 7) = a (.wire 77 51) * a (.virt 15307) := by
  have c39846 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.1
  have c39847 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.1
  have c39848 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.1
  have e_642_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_1
  simp only [← c39846, ← c39847, ← c39848] at e_642_1
  have hr := e_642_1
  linear_combination hr

theorem publicBatchWrapper86_f12485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 11) = a (.wire 77 51) * a (.virt 15308) := by
  have c39849 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.1
  have c39850 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39851 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_2
  simp only [← c39849, ← c39850, ← c39851] at e_642_2
  have hr := e_642_2
  linear_combination hr

theorem publicBatchWrapper86_f12486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 15) = a (.wire 77 51) * a (.virt 15309) := by
  have c39852 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39853 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39854 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_3
  simp only [← c39852, ← c39853, ← c39854] at e_642_3
  have hr := e_642_3
  linear_combination hr

theorem publicBatchWrapper86_f12487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 19) = a (.wire 77 51) * a (.virt 15311) := by
  have c39855 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39856 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39857 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_4
  simp only [← c39855, ← c39856, ← c39857] at e_642_4
  have hr := e_642_4
  linear_combination hr

theorem publicBatchWrapper86_f12488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 23) = a (.wire 77 51) * a (.virt 15312) := by
  have c39858 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39859 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39860 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_5
  simp only [← c39858, ← c39859, ← c39860] at e_642_5
  have hr := e_642_5
  linear_combination hr

theorem publicBatchWrapper86_f12489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 27) = a (.wire 77 51) * a (.virt 15313) := by
  have c39861 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39862 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39863 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_6
  simp only [← c39861, ← c39862, ← c39863] at e_642_6
  have hr := e_642_6
  linear_combination hr

theorem publicBatchWrapper86_f12490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 31) = a (.wire 77 51) * a (.virt 15314) := by
  have c39864 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39865 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39866 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_7
  simp only [← c39864, ← c39865, ← c39866] at e_642_7
  have hr := e_642_7
  linear_combination hr

theorem publicBatchWrapper86_f12491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 35) = a (.wire 77 51) * a (.virt 15316) := by
  have c39867 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39868 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39869 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_8
  simp only [← c39867, ← c39868, ← c39869] at e_642_8
  have hr := e_642_8
  linear_combination hr

theorem publicBatchWrapper86_f12492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 39) = a (.wire 77 51) * a (.virt 15317) := by
  have c39870 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39871 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39872 := (publicBatchWrapper86_copies1246 a h).1
  have e_642_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_9
  simp only [← c39870, ← c39871, ← c39872] at e_642_9
  have hr := e_642_9
  linear_combination hr

theorem publicBatchWrapper86_f12493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 43) = a (.wire 77 51) * a (.virt 15318) := by
  have c39873 := (publicBatchWrapper86_copies1246 a h).2.1
  have c39874 := (publicBatchWrapper86_copies1246 a h).2.2.1
  have c39875 := (publicBatchWrapper86_copies1246 a h).2.2.2.1
  have e_642_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_10
  simp only [← c39873, ← c39874, ← c39875] at e_642_10
  have hr := e_642_10
  linear_combination hr

theorem publicBatchWrapper86_f12494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 47) = a (.wire 77 51) * a (.virt 15319) := by
  have c39876 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.1
  have c39877 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.1
  have c39878 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.1
  have e_642_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_11
  simp only [← c39876, ← c39877, ← c39878] at e_642_11
  have hr := e_642_11
  linear_combination hr

theorem publicBatchWrapper86_f12495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 51) = a (.wire 77 51) * a (.virt 15321) := by
  have c39879 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.1
  have c39880 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.1
  have c39881 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.1
  have e_642_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_12
  simp only [← c39879, ← c39880, ← c39881] at e_642_12
  have hr := e_642_12
  linear_combination hr

theorem publicBatchWrapper86_f12496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 55) = a (.wire 77 51) * a (.virt 15322) := by
  have c39882 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39883 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39884 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_13
  simp only [← c39882, ← c39883, ← c39884] at e_642_13
  have hr := e_642_13
  linear_combination hr

theorem publicBatchWrapper86_f12497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 59) = a (.wire 77 51) * a (.virt 15323) := by
  have c39885 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39886 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39887 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_14
  simp only [← c39885, ← c39886, ← c39887] at e_642_14
  have hr := e_642_14
  linear_combination hr

theorem publicBatchWrapper86_f12498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 63) = a (.wire 77 51) * a (.virt 15324) := by
  have c39888 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39889 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39890 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_15
  simp only [← c39888, ← c39889, ← c39890] at e_642_15
  have hr := e_642_15
  linear_combination hr

theorem publicBatchWrapper86_f12499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 67) = a (.wire 77 51) * a (.virt 15326) := by
  have c39891 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39892 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39893 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_16
  simp only [← c39891, ← c39892, ← c39893] at e_642_16
  have hr := e_642_16
  linear_combination hr

theorem publicBatchWrapper86_f12500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 71) = a (.wire 77 51) * a (.virt 15327) := by
  have c39894 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39895 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39896 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_17
  simp only [← c39894, ← c39895, ← c39896] at e_642_17
  have hr := e_642_17
  linear_combination hr

theorem publicBatchWrapper86_f12501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 75) = a (.wire 77 51) * a (.virt 15328) := by
  have c39897 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39898 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39899 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_18
  simp only [← c39897, ← c39898, ← c39899] at e_642_18
  have hr := e_642_18
  linear_combination hr

theorem publicBatchWrapper86_f12502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 79) = a (.wire 77 51) * a (.virt 15329) := by
  have c39900 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39901 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39902 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_19
  simp only [← c39900, ← c39901, ← c39902] at e_642_19
  have hr := e_642_19
  linear_combination hr

theorem publicBatchWrapper86_f12503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 3) = a (.wire 77 51) * a (.virt 15331) := by
  have c39903 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39904 := (publicBatchWrapper86_copies1247 a h).1
  have c39905 := (publicBatchWrapper86_copies1247 a h).2.1
  have e_643_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_0
  simp only [← c39903, ← c39904, ← c39905] at e_643_0
  have hr := e_643_0
  linear_combination hr

theorem publicBatchWrapper86_f12504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 7) = a (.wire 77 51) * a (.virt 15332) := by
  have c39906 := (publicBatchWrapper86_copies1247 a h).2.2.1
  have c39907 := (publicBatchWrapper86_copies1247 a h).2.2.2.1
  have c39908 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.1
  have e_643_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_1
  simp only [← c39906, ← c39907, ← c39908] at e_643_1
  have hr := e_643_1
  linear_combination hr

theorem publicBatchWrapper86_f12505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 11) = a (.wire 77 51) * a (.virt 15333) := by
  have c39909 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.1
  have c39910 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.1
  have c39911 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.1
  have e_643_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_2
  simp only [← c39909, ← c39910, ← c39911] at e_643_2
  have hr := e_643_2
  linear_combination hr

theorem publicBatchWrapper86_f12506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 15) = a (.wire 77 51) * a (.virt 15334) := by
  have c39912 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.1
  have c39913 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.1
  have c39914 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_643_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_3
  simp only [← c39912, ← c39913, ← c39914] at e_643_3
  have hr := e_643_3
  linear_combination hr

theorem publicBatchWrapper86_f12507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 19) = a (.wire 77 51) * a (.virt 15336) := by
  have c39915 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39916 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39917 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_4
  simp only [← c39915, ← c39916, ← c39917] at e_643_4
  have hr := e_643_4
  linear_combination hr

theorem publicBatchWrapper86_f12508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 23) = a (.wire 77 51) * a (.virt 15337) := by
  have c39918 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39919 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39920 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_5
  simp only [← c39918, ← c39919, ← c39920] at e_643_5
  have hr := e_643_5
  linear_combination hr

theorem publicBatchWrapper86_f12509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 27) = a (.wire 77 51) * a (.virt 15338) := by
  have c39921 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39922 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39923 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_6
  simp only [← c39921, ← c39922, ← c39923] at e_643_6
  have hr := e_643_6
  linear_combination hr

theorem publicBatchWrapper86_f12510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 31) = a (.wire 77 51) * a (.virt 15339) := by
  have c39924 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39925 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39926 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_7
  simp only [← c39924, ← c39925, ← c39926] at e_643_7
  have hr := e_643_7
  linear_combination hr

theorem publicBatchWrapper86_f12511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 35) = a (.wire 77 51) * a (.virt 15341) := by
  have c39927 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39928 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39929 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_8
  simp only [← c39927, ← c39928, ← c39929] at e_643_8
  have hr := e_643_8
  linear_combination hr

theorem publicBatchWrapper86_f12512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 39) = a (.wire 77 51) * a (.virt 15342) := by
  have c39930 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39931 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39932 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_9
  simp only [← c39930, ← c39931, ← c39932] at e_643_9
  have hr := e_643_9
  linear_combination hr

theorem publicBatchWrapper86_f12513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 43) = a (.wire 77 51) * a (.virt 15343) := by
  have c39933 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39934 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39935 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_643_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_10
  simp only [← c39933, ← c39934, ← c39935] at e_643_10
  have hr := e_643_10
  linear_combination hr

theorem publicBatchWrapper86_f12514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 47) = a (.wire 77 51) * a (.virt 15344) := by
  have c39936 := (publicBatchWrapper86_copies1248 a h).1
  have c39937 := (publicBatchWrapper86_copies1248 a h).2.1
  have c39938 := (publicBatchWrapper86_copies1248 a h).2.2.1
  have e_643_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_11
  simp only [← c39936, ← c39937, ← c39938] at e_643_11
  have hr := e_643_11
  linear_combination hr

theorem publicBatchWrapper86_f12515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 51) = a (.wire 77 51) * a (.virt 15346) := by
  have c39939 := (publicBatchWrapper86_copies1248 a h).2.2.2.1
  have c39940 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.1
  have c39941 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.1
  have e_643_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_12
  simp only [← c39939, ← c39940, ← c39941] at e_643_12
  have hr := e_643_12
  linear_combination hr

theorem publicBatchWrapper86_f12516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 55) = a (.wire 77 51) * a (.virt 15347) := by
  have c39942 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.1
  have c39943 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.1
  have c39944 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.1
  have e_643_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_13
  simp only [← c39942, ← c39943, ← c39944] at e_643_13
  have hr := e_643_13
  linear_combination hr

theorem publicBatchWrapper86_f12517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 59) = a (.wire 77 51) * a (.virt 15348) := by
  have c39945 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.1
  have c39946 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39947 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_14
  simp only [← c39945, ← c39946, ← c39947] at e_643_14
  have hr := e_643_14
  linear_combination hr

theorem publicBatchWrapper86_f12518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 63) = a (.wire 77 51) * a (.virt 15349) := by
  have c39948 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39949 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39950 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_15
  simp only [← c39948, ← c39949, ← c39950] at e_643_15
  have hr := e_643_15
  linear_combination hr

theorem publicBatchWrapper86_f12519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 67) = a (.wire 77 51) * a (.virt 15351) := by
  have c39951 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39952 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39953 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_16
  simp only [← c39951, ← c39952, ← c39953] at e_643_16
  have hr := e_643_16
  linear_combination hr

theorem publicBatchWrapper86_f12520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 71) = a (.wire 77 51) * a (.virt 15352) := by
  have c39954 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39955 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39956 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_17
  simp only [← c39954, ← c39955, ← c39956] at e_643_17
  have hr := e_643_17
  linear_combination hr

theorem publicBatchWrapper86_f12521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 75) = a (.wire 77 51) * a (.virt 15353) := by
  have c39957 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39958 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39959 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_18
  simp only [← c39957, ← c39958, ← c39959] at e_643_18
  have hr := e_643_18
  linear_combination hr

theorem publicBatchWrapper86_f12522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 79) = a (.wire 77 51) * a (.virt 15354) := by
  have c39960 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39961 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39962 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_19
  simp only [← c39960, ← c39961, ← c39962] at e_643_19
  have hr := e_643_19
  linear_combination hr

theorem publicBatchWrapper86_f12523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 3) = a (.wire 77 51) * a (.virt 15356) := by
  have c39963 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39964 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39965 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_0
  simp only [← c39963, ← c39964, ← c39965] at e_644_0
  have hr := e_644_0
  linear_combination hr

theorem publicBatchWrapper86_f12524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 7) = a (.wire 77 51) * a (.virt 15357) := by
  have c39966 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39967 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39968 := (publicBatchWrapper86_copies1249 a h).1
  have e_644_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_1
  simp only [← c39966, ← c39967, ← c39968] at e_644_1
  have hr := e_644_1
  linear_combination hr

theorem publicBatchWrapper86_f12525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 11) = a (.wire 77 51) * a (.virt 15358) := by
  have c39969 := (publicBatchWrapper86_copies1249 a h).2.1
  have c39970 := (publicBatchWrapper86_copies1249 a h).2.2.1
  have c39971 := (publicBatchWrapper86_copies1249 a h).2.2.2.1
  have e_644_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_2
  simp only [← c39969, ← c39970, ← c39971] at e_644_2
  have hr := e_644_2
  linear_combination hr

theorem publicBatchWrapper86_f12526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 15) = a (.wire 77 51) * a (.virt 15359) := by
  have c39972 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.1
  have c39973 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.1
  have c39974 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.1
  have e_644_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_3
  simp only [← c39972, ← c39973, ← c39974] at e_644_3
  have hr := e_644_3
  linear_combination hr

theorem publicBatchWrapper86_f12527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 19) = a (.wire 77 51) * a (.virt 15361) := by
  have c39975 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.1
  have c39976 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.1
  have c39977 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.1
  have e_644_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_4
  simp only [← c39975, ← c39976, ← c39977] at e_644_4
  have hr := e_644_4
  linear_combination hr

theorem publicBatchWrapper86_f12528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 23) = a (.wire 77 51) * a (.virt 15362) := by
  have c39978 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39979 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39980 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_5
  simp only [← c39978, ← c39979, ← c39980] at e_644_5
  have hr := e_644_5
  linear_combination hr

theorem publicBatchWrapper86_f12529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 27) = a (.wire 77 51) * a (.virt 15363) := by
  have c39981 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39982 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39983 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_6
  simp only [← c39981, ← c39982, ← c39983] at e_644_6
  have hr := e_644_6
  linear_combination hr

theorem publicBatchWrapper86_f12530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 31) = a (.wire 77 51) * a (.virt 15364) := by
  have c39984 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39985 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39986 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_7
  simp only [← c39984, ← c39985, ← c39986] at e_644_7
  have hr := e_644_7
  linear_combination hr

theorem publicBatchWrapper86_f12531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 35) = a (.wire 77 51) * a (.virt 15366) := by
  have c39987 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39988 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39989 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_8
  simp only [← c39987, ← c39988, ← c39989] at e_644_8
  have hr := e_644_8
  linear_combination hr

theorem publicBatchWrapper86_f12532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 39) = a (.wire 77 51) * a (.virt 15367) := by
  have c39990 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39991 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39992 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_9
  simp only [← c39990, ← c39991, ← c39992] at e_644_9
  have hr := e_644_9
  linear_combination hr

theorem publicBatchWrapper86_f12533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 43) = a (.wire 77 51) * a (.virt 15368) := by
  have c39993 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39994 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39995 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_10
  simp only [← c39993, ← c39994, ← c39995] at e_644_10
  have hr := e_644_10
  linear_combination hr

theorem publicBatchWrapper86_f12534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 47) = a (.wire 77 51) * a (.virt 15369) := by
  have c39996 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39997 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39998 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_11
  simp only [← c39996, ← c39997, ← c39998] at e_644_11
  have hr := e_644_11
  linear_combination hr

theorem publicBatchWrapper86_f12535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 51) = a (.wire 79 7) * a (.virt 15411) := by
  have c39999 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40000 := (publicBatchWrapper86_copies1250 a h).1
  have c40001 := (publicBatchWrapper86_copies1250 a h).2.1
  have e_644_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_12
  simp only [← c39999, ← c40000, ← c40001] at e_644_12
  have hr := e_644_12
  linear_combination hr

theorem publicBatchWrapper86_f12536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 55) = a (.wire 79 7) * a (.virt 15412) := by
  have c40002 := (publicBatchWrapper86_copies1250 a h).2.2.1
  have c40003 := (publicBatchWrapper86_copies1250 a h).2.2.2.1
  have c40004 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.1
  have e_644_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_13
  simp only [← c40002, ← c40003, ← c40004] at e_644_13
  have hr := e_644_13
  linear_combination hr

theorem publicBatchWrapper86_f12537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 59) = a (.wire 79 7) * a (.virt 15413) := by
  have c40005 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.1
  have c40006 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.1
  have c40007 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.1
  have e_644_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_14
  simp only [← c40005, ← c40006, ← c40007] at e_644_14
  have hr := e_644_14
  linear_combination hr

theorem publicBatchWrapper86_f12538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 63) = a (.wire 79 7) * a (.virt 15414) := by
  have c40008 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.1
  have c40009 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.1
  have c40010 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_644_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_15
  simp only [← c40008, ← c40009, ← c40010] at e_644_15
  have hr := e_644_15
  linear_combination hr

theorem publicBatchWrapper86_f12539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 67) = a (.wire 79 7) * a (.virt 15416) := by
  have c40011 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40012 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40013 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_16
  simp only [← c40011, ← c40012, ← c40013] at e_644_16
  have hr := e_644_16
  linear_combination hr

theorem publicBatchWrapper86_f12540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 71) = a (.wire 79 7) * a (.virt 15417) := by
  have c40014 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40015 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40016 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_17
  simp only [← c40014, ← c40015, ← c40016] at e_644_17
  have hr := e_644_17
  linear_combination hr

theorem publicBatchWrapper86_f12541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 75) = a (.wire 79 7) * a (.virt 15418) := by
  have c40017 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40018 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40019 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_18
  simp only [← c40017, ← c40018, ← c40019] at e_644_18
  have hr := e_644_18
  linear_combination hr

theorem publicBatchWrapper86_f12542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 79) = a (.wire 79 7) * a (.virt 15419) := by
  have c40020 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40021 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40022 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_19
  simp only [← c40020, ← c40021, ← c40022] at e_644_19
  have hr := e_644_19
  linear_combination hr

theorem publicBatchWrapper86_f12543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 3) = a (.wire 79 7) * a (.virt 15421) := by
  have c40023 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40024 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40025 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_0
  simp only [← c40023, ← c40024, ← c40025] at e_645_0
  have hr := e_645_0
  linear_combination hr

theorem publicBatchWrapper86_f12544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 7) = a (.wire 79 7) * a (.virt 15422) := by
  have c40026 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40027 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40028 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_1
  simp only [← c40026, ← c40027, ← c40028] at e_645_1
  have hr := e_645_1
  linear_combination hr

theorem publicBatchWrapper86_f12545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 11) = a (.wire 79 7) * a (.virt 15423) := by
  have c40029 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40030 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40031 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_645_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_2
  simp only [← c40029, ← c40030, ← c40031] at e_645_2
  have hr := e_645_2
  linear_combination hr

theorem publicBatchWrapper86_f12546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 15) = a (.wire 79 7) * a (.virt 15424) := by
  have c40032 := (publicBatchWrapper86_copies1251 a h).1
  have c40033 := (publicBatchWrapper86_copies1251 a h).2.1
  have c40034 := (publicBatchWrapper86_copies1251 a h).2.2.1
  have e_645_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_3
  simp only [← c40032, ← c40033, ← c40034] at e_645_3
  have hr := e_645_3
  linear_combination hr

theorem publicBatchWrapper86_f12547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 19) = a (.wire 79 7) * a (.virt 15426) := by
  have c40035 := (publicBatchWrapper86_copies1251 a h).2.2.2.1
  have c40036 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.1
  have c40037 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.1
  have e_645_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_4
  simp only [← c40035, ← c40036, ← c40037] at e_645_4
  have hr := e_645_4
  linear_combination hr

theorem publicBatchWrapper86_f12548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 23) = a (.wire 79 7) * a (.virt 15427) := by
  have c40038 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.1
  have c40039 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.1
  have c40040 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.1
  have e_645_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_5
  simp only [← c40038, ← c40039, ← c40040] at e_645_5
  have hr := e_645_5
  linear_combination hr

theorem publicBatchWrapper86_f12549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 27) = a (.wire 79 7) * a (.virt 15428) := by
  have c40041 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.1
  have c40042 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40043 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_6
  simp only [← c40041, ← c40042, ← c40043] at e_645_6
  have hr := e_645_6
  linear_combination hr

theorem publicBatchWrapper86_f12550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 31) = a (.wire 79 7) * a (.virt 15429) := by
  have c40044 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40045 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40046 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_7
  simp only [← c40044, ← c40045, ← c40046] at e_645_7
  have hr := e_645_7
  linear_combination hr

theorem publicBatchWrapper86_f12551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 35) = a (.wire 79 7) * a (.virt 15431) := by
  have c40047 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40048 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40049 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_8
  simp only [← c40047, ← c40048, ← c40049] at e_645_8
  have hr := e_645_8
  linear_combination hr

theorem publicBatchWrapper86_f12552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 39) = a (.wire 79 7) * a (.virt 15432) := by
  have c40050 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40051 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40052 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_9
  simp only [← c40050, ← c40051, ← c40052] at e_645_9
  have hr := e_645_9
  linear_combination hr

theorem publicBatchWrapper86_f12553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 43) = a (.wire 79 7) * a (.virt 15433) := by
  have c40053 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40054 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40055 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_10
  simp only [← c40053, ← c40054, ← c40055] at e_645_10
  have hr := e_645_10
  linear_combination hr

theorem publicBatchWrapper86_f12554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 47) = a (.wire 79 7) * a (.virt 15434) := by
  have c40056 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40057 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40058 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_11
  simp only [← c40056, ← c40057, ← c40058] at e_645_11
  have hr := e_645_11
  linear_combination hr

theorem publicBatchWrapper86_f12555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 51) = a (.wire 79 7) * a (.virt 15436) := by
  have c40059 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40060 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40061 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_12
  simp only [← c40059, ← c40060, ← c40061] at e_645_12
  have hr := e_645_12
  linear_combination hr

theorem publicBatchWrapper86_f12556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 55) = a (.wire 79 7) * a (.virt 15437) := by
  have c40062 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40063 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40064 := (publicBatchWrapper86_copies1252 a h).1
  have e_645_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_13
  simp only [← c40062, ← c40063, ← c40064] at e_645_13
  have hr := e_645_13
  linear_combination hr

theorem publicBatchWrapper86_f12557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 59) = a (.wire 79 7) * a (.virt 15438) := by
  have c40065 := (publicBatchWrapper86_copies1252 a h).2.1
  have c40066 := (publicBatchWrapper86_copies1252 a h).2.2.1
  have c40067 := (publicBatchWrapper86_copies1252 a h).2.2.2.1
  have e_645_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_14
  simp only [← c40065, ← c40066, ← c40067] at e_645_14
  have hr := e_645_14
  linear_combination hr

theorem publicBatchWrapper86_f12558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 63) = a (.wire 79 7) * a (.virt 15439) := by
  have c40068 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.1
  have c40069 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.1
  have c40070 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.1
  have e_645_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_15
  simp only [← c40068, ← c40069, ← c40070] at e_645_15
  have hr := e_645_15
  linear_combination hr

theorem publicBatchWrapper86_f12559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 67) = a (.wire 79 7) * a (.virt 15441) := by
  have c40071 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.1
  have c40072 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.1
  have c40073 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.1
  have e_645_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_16
  simp only [← c40071, ← c40072, ← c40073] at e_645_16
  have hr := e_645_16
  linear_combination hr

theorem publicBatchWrapper86_f12560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 71) = a (.wire 79 7) * a (.virt 15442) := by
  have c40074 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40075 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40076 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_17
  simp only [← c40074, ← c40075, ← c40076] at e_645_17
  have hr := e_645_17
  linear_combination hr

theorem publicBatchWrapper86_f12561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 75) = a (.wire 79 7) * a (.virt 15443) := by
  have c40077 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40078 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40079 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_18
  simp only [← c40077, ← c40078, ← c40079] at e_645_18
  have hr := e_645_18
  linear_combination hr

theorem publicBatchWrapper86_f12562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 79) = a (.wire 79 7) * a (.virt 15444) := by
  have c40080 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40081 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40082 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_19
  simp only [← c40080, ← c40081, ← c40082] at e_645_19
  have hr := e_645_19
  linear_combination hr

theorem publicBatchWrapper86_f12563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 3) = a (.wire 79 7) * a (.virt 15446) := by
  have c40083 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40084 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40085 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_0
  simp only [← c40083, ← c40084, ← c40085] at e_646_0
  have hr := e_646_0
  linear_combination hr

theorem publicBatchWrapper86_f12564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 7) = a (.wire 79 7) * a (.virt 15447) := by
  have c40086 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40087 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40088 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_1
  simp only [← c40086, ← c40087, ← c40088] at e_646_1
  have hr := e_646_1
  linear_combination hr

theorem publicBatchWrapper86_f12565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 11) = a (.wire 79 7) * a (.virt 15448) := by
  have c40089 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40090 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40091 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_2
  simp only [← c40089, ← c40090, ← c40091] at e_646_2
  have hr := e_646_2
  linear_combination hr

theorem publicBatchWrapper86_f12566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 15) = a (.wire 79 7) * a (.virt 15449) := by
  have c40092 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40093 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40094 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_3
  simp only [← c40092, ← c40093, ← c40094] at e_646_3
  have hr := e_646_3
  linear_combination hr

theorem publicBatchWrapper86_f12567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 19) = a (.wire 79 7) * a (.virt 15451) := by
  have c40095 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40096 := (publicBatchWrapper86_copies1253 a h).1
  have c40097 := (publicBatchWrapper86_copies1253 a h).2.1
  have e_646_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_4
  simp only [← c40095, ← c40096, ← c40097] at e_646_4
  have hr := e_646_4
  linear_combination hr

theorem publicBatchWrapper86_f12568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 23) = a (.wire 79 7) * a (.virt 15452) := by
  have c40098 := (publicBatchWrapper86_copies1253 a h).2.2.1
  have c40099 := (publicBatchWrapper86_copies1253 a h).2.2.2.1
  have c40100 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.1
  have e_646_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_5
  simp only [← c40098, ← c40099, ← c40100] at e_646_5
  have hr := e_646_5
  linear_combination hr

theorem publicBatchWrapper86_f12569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 27) = a (.wire 79 7) * a (.virt 15453) := by
  have c40101 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.1
  have c40102 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.1
  have c40103 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.1
  have e_646_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_6
  simp only [← c40101, ← c40102, ← c40103] at e_646_6
  have hr := e_646_6
  linear_combination hr

theorem publicBatchWrapper86_f12570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 31) = a (.wire 79 7) * a (.virt 15454) := by
  have c40104 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.1
  have c40105 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.1
  have c40106 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_646_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_7
  simp only [← c40104, ← c40105, ← c40106] at e_646_7
  have hr := e_646_7
  linear_combination hr

theorem publicBatchWrapper86_f12571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 35) = a (.wire 79 7) * a (.virt 15456) := by
  have c40107 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40108 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40109 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_8
  simp only [← c40107, ← c40108, ← c40109] at e_646_8
  have hr := e_646_8
  linear_combination hr

theorem publicBatchWrapper86_f12572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 39) = a (.wire 79 7) * a (.virt 15457) := by
  have c40110 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40111 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40112 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_9
  simp only [← c40110, ← c40111, ← c40112] at e_646_9
  have hr := e_646_9
  linear_combination hr

theorem publicBatchWrapper86_f12573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 43) = a (.wire 79 7) * a (.virt 15458) := by
  have c40113 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40114 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40115 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_10
  simp only [← c40113, ← c40114, ← c40115] at e_646_10
  have hr := e_646_10
  linear_combination hr

theorem publicBatchWrapper86_f12574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 47) = a (.wire 79 7) * a (.virt 15459) := by
  have c40116 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40117 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40118 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_11
  simp only [← c40116, ← c40117, ← c40118] at e_646_11
  have hr := e_646_11
  linear_combination hr

theorem publicBatchWrapper86_f12575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 51) = a (.wire 79 7) * a (.virt 15461) := by
  have c40119 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40120 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40121 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_12
  simp only [← c40119, ← c40120, ← c40121] at e_646_12
  have hr := e_646_12
  linear_combination hr

theorem publicBatchWrapper86_f12576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 55) = a (.wire 79 7) * a (.virt 15462) := by
  have c40122 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40123 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40124 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_13
  simp only [← c40122, ← c40123, ← c40124] at e_646_13
  have hr := e_646_13
  linear_combination hr

theorem publicBatchWrapper86_f12577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 59) = a (.wire 79 7) * a (.virt 15463) := by
  have c40125 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40126 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40127 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_646_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_14
  simp only [← c40125, ← c40126, ← c40127] at e_646_14
  have hr := e_646_14
  linear_combination hr

theorem publicBatchWrapper86_f12578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 63) = a (.wire 79 7) * a (.virt 15464) := by
  have c40128 := (publicBatchWrapper86_copies1254 a h).1
  have c40129 := (publicBatchWrapper86_copies1254 a h).2.1
  have c40130 := (publicBatchWrapper86_copies1254 a h).2.2.1
  have e_646_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_15
  simp only [← c40128, ← c40129, ← c40130] at e_646_15
  have hr := e_646_15
  linear_combination hr

theorem publicBatchWrapper86_f12579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 67) = a (.wire 79 7) * a (.virt 15466) := by
  have c40131 := (publicBatchWrapper86_copies1254 a h).2.2.2.1
  have c40132 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.1
  have c40133 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.1
  have e_646_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_16
  simp only [← c40131, ← c40132, ← c40133] at e_646_16
  have hr := e_646_16
  linear_combination hr

theorem publicBatchWrapper86_f12580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 71) = a (.wire 79 7) * a (.virt 15467) := by
  have c40134 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.1
  have c40135 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.1
  have c40136 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.1
  have e_646_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_17
  simp only [← c40134, ← c40135, ← c40136] at e_646_17
  have hr := e_646_17
  linear_combination hr

theorem publicBatchWrapper86_f12581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 75) = a (.wire 79 7) * a (.virt 15468) := by
  have c40137 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.1
  have c40138 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40139 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_18
  simp only [← c40137, ← c40138, ← c40139] at e_646_18
  have hr := e_646_18
  linear_combination hr

theorem publicBatchWrapper86_f12582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 79) = a (.wire 79 7) * a (.virt 15469) := by
  have c40140 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40141 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40142 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_19
  simp only [← c40140, ← c40141, ← c40142] at e_646_19
  have hr := e_646_19
  linear_combination hr

theorem publicBatchWrapper86_f12583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 3) = a (.wire 79 7) * a (.virt 15471) := by
  have c40143 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40144 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40145 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_0
  simp only [← c40143, ← c40144, ← c40145] at e_647_0
  have hr := e_647_0
  linear_combination hr

theorem publicBatchWrapper86_f12584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 7) = a (.wire 79 7) * a (.virt 15472) := by
  have c40146 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40147 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40148 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_1
  simp only [← c40146, ← c40147, ← c40148] at e_647_1
  have hr := e_647_1
  linear_combination hr

theorem publicBatchWrapper86_f12585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 11) = a (.wire 79 7) * a (.virt 15473) := by
  have c40149 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40150 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40151 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_2
  simp only [← c40149, ← c40150, ← c40151] at e_647_2
  have hr := e_647_2
  linear_combination hr

theorem publicBatchWrapper86_f12586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 15) = a (.wire 79 7) * a (.virt 15474) := by
  have c40152 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40153 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40154 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_3
  simp only [← c40152, ← c40153, ← c40154] at e_647_3
  have hr := e_647_3
  linear_combination hr

theorem publicBatchWrapper86_f12587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 19) = a (.wire 79 7) * a (.virt 15476) := by
  have c40155 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40156 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40157 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_4
  simp only [← c40155, ← c40156, ← c40157] at e_647_4
  have hr := e_647_4
  linear_combination hr

theorem publicBatchWrapper86_f12588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 23) = a (.wire 79 7) * a (.virt 15477) := by
  have c40158 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40159 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40160 := (publicBatchWrapper86_copies1255 a h).1
  have e_647_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_5
  simp only [← c40158, ← c40159, ← c40160] at e_647_5
  have hr := e_647_5
  linear_combination hr

theorem publicBatchWrapper86_f12589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 27) = a (.wire 79 7) * a (.virt 15478) := by
  have c40161 := (publicBatchWrapper86_copies1255 a h).2.1
  have c40162 := (publicBatchWrapper86_copies1255 a h).2.2.1
  have c40163 := (publicBatchWrapper86_copies1255 a h).2.2.2.1
  have e_647_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_6
  simp only [← c40161, ← c40162, ← c40163] at e_647_6
  have hr := e_647_6
  linear_combination hr

theorem publicBatchWrapper86_f12590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 31) = a (.wire 79 7) * a (.virt 15479) := by
  have c40164 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.1
  have c40165 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.1
  have c40166 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.1
  have e_647_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_7
  simp only [← c40164, ← c40165, ← c40166] at e_647_7
  have hr := e_647_7
  linear_combination hr

theorem publicBatchWrapper86_f12591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 35) = a (.wire 79 7) * a (.virt 15481) := by
  have c40167 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.1
  have c40168 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.1
  have c40169 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.1
  have e_647_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_8
  simp only [← c40167, ← c40168, ← c40169] at e_647_8
  have hr := e_647_8
  linear_combination hr

theorem publicBatchWrapper86_f12592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 39) = a (.wire 79 7) * a (.virt 15482) := by
  have c40170 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40171 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40172 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_9
  simp only [← c40170, ← c40171, ← c40172] at e_647_9
  have hr := e_647_9
  linear_combination hr

theorem publicBatchWrapper86_f12593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 43) = a (.wire 79 7) * a (.virt 15483) := by
  have c40173 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40174 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40175 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_10
  simp only [← c40173, ← c40174, ← c40175] at e_647_10
  have hr := e_647_10
  linear_combination hr

theorem publicBatchWrapper86_f12594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 47) = a (.wire 79 7) * a (.virt 15484) := by
  have c40176 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40177 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40178 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_11
  simp only [← c40176, ← c40177, ← c40178] at e_647_11
  have hr := e_647_11
  linear_combination hr

theorem publicBatchWrapper86_f12595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 51) = a (.wire 79 7) * a (.virt 15486) := by
  have c40179 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40180 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40181 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_12
  simp only [← c40179, ← c40180, ← c40181] at e_647_12
  have hr := e_647_12
  linear_combination hr

theorem publicBatchWrapper86_f12596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 55) = a (.wire 79 7) * a (.virt 15487) := by
  have c40182 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40183 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40184 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_13
  simp only [← c40182, ← c40183, ← c40184] at e_647_13
  have hr := e_647_13
  linear_combination hr

theorem publicBatchWrapper86_f12597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 59) = a (.wire 79 7) * a (.virt 15488) := by
  have c40185 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40186 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40187 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_14
  simp only [← c40185, ← c40186, ← c40187] at e_647_14
  have hr := e_647_14
  linear_combination hr

theorem publicBatchWrapper86_f12598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 63) = a (.wire 79 7) * a (.virt 15489) := by
  have c40188 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40189 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40190 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_15
  simp only [← c40188, ← c40189, ← c40190] at e_647_15
  have hr := e_647_15
  linear_combination hr

theorem publicBatchWrapper86_f12599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 67) = a (.wire 79 7) * a (.virt 15491) := by
  have c40191 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40192 := (publicBatchWrapper86_copies1256 a h).1
  have c40193 := (publicBatchWrapper86_copies1256 a h).2.1
  have e_647_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_16
  simp only [← c40191, ← c40192, ← c40193] at e_647_16
  have hr := e_647_16
  linear_combination hr

theorem publicBatchWrapper86_f12600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 71) = a (.wire 79 7) * a (.virt 15492) := by
  have c40194 := (publicBatchWrapper86_copies1256 a h).2.2.1
  have c40195 := (publicBatchWrapper86_copies1256 a h).2.2.2.1
  have c40196 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.1
  have e_647_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_17
  simp only [← c40194, ← c40195, ← c40196] at e_647_17
  have hr := e_647_17
  linear_combination hr

theorem publicBatchWrapper86_f12601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 75) = a (.wire 79 7) * a (.virt 15493) := by
  have c40197 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.1
  have c40198 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.1
  have c40199 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.1
  have e_647_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_18
  simp only [← c40197, ← c40198, ← c40199] at e_647_18
  have hr := e_647_18
  linear_combination hr

theorem publicBatchWrapper86_f12602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 79) = a (.wire 79 7) * a (.virt 15494) := by
  have c40200 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.1
  have c40201 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.1
  have c40202 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_647_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_19
  simp only [← c40200, ← c40201, ← c40202] at e_647_19
  have hr := e_647_19
  linear_combination hr

theorem publicBatchWrapper86_f12603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 3) = a (.wire 79 7) * a (.virt 15496) := by
  have c40203 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40204 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40205 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_0
  simp only [← c40203, ← c40204, ← c40205] at e_648_0
  have hr := e_648_0
  linear_combination hr

theorem publicBatchWrapper86_f12604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 7) = a (.wire 79 7) * a (.virt 15497) := by
  have c40206 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40207 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40208 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_1
  simp only [← c40206, ← c40207, ← c40208] at e_648_1
  have hr := e_648_1
  linear_combination hr

theorem publicBatchWrapper86_f12605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 11) = a (.wire 79 7) * a (.virt 15498) := by
  have c40209 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40210 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40211 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_2
  simp only [← c40209, ← c40210, ← c40211] at e_648_2
  have hr := e_648_2
  linear_combination hr

theorem publicBatchWrapper86_f12606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 15) = a (.wire 79 7) * a (.virt 15499) := by
  have c40212 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40213 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40214 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_3
  simp only [← c40212, ← c40213, ← c40214] at e_648_3
  have hr := e_648_3
  linear_combination hr

theorem publicBatchWrapper86_f12607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 19) = a (.wire 79 7) * a (.virt 15501) := by
  have c40215 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40216 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40217 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_4
  simp only [← c40215, ← c40216, ← c40217] at e_648_4
  have hr := e_648_4
  linear_combination hr

theorem publicBatchWrapper86_f12608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 23) = a (.wire 79 7) * a (.virt 15502) := by
  have c40218 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40219 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40220 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_5
  simp only [← c40218, ← c40219, ← c40220] at e_648_5
  have hr := e_648_5
  linear_combination hr

theorem publicBatchWrapper86_f12609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 27) = a (.wire 79 7) * a (.virt 15503) := by
  have c40221 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40222 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40223 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_648_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_6
  simp only [← c40221, ← c40222, ← c40223] at e_648_6
  have hr := e_648_6
  linear_combination hr

theorem publicBatchWrapper86_f12610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 31) = a (.wire 79 7) * a (.virt 15504) := by
  have c40224 := (publicBatchWrapper86_copies1257 a h).1
  have c40225 := (publicBatchWrapper86_copies1257 a h).2.1
  have c40226 := (publicBatchWrapper86_copies1257 a h).2.2.1
  have e_648_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_7
  simp only [← c40224, ← c40225, ← c40226] at e_648_7
  have hr := e_648_7
  linear_combination hr

theorem publicBatchWrapper86_f12611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 35) = a (.wire 79 7) * a (.virt 15506) := by
  have c40227 := (publicBatchWrapper86_copies1257 a h).2.2.2.1
  have c40228 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.1
  have c40229 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.1
  have e_648_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_8
  simp only [← c40227, ← c40228, ← c40229] at e_648_8
  have hr := e_648_8
  linear_combination hr

theorem publicBatchWrapper86_f12612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 39) = a (.wire 79 7) * a (.virt 15507) := by
  have c40230 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.1
  have c40231 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.1
  have c40232 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.1
  have e_648_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_9
  simp only [← c40230, ← c40231, ← c40232] at e_648_9
  have hr := e_648_9
  linear_combination hr

theorem publicBatchWrapper86_f12613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 43) = a (.wire 79 7) * a (.virt 15508) := by
  have c40233 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.1
  have c40234 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40235 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_10
  simp only [← c40233, ← c40234, ← c40235] at e_648_10
  have hr := e_648_10
  linear_combination hr

theorem publicBatchWrapper86_f12614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 47) = a (.wire 79 7) * a (.virt 15509) := by
  have c40236 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40237 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40238 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_11
  simp only [← c40236, ← c40237, ← c40238] at e_648_11
  have hr := e_648_11
  linear_combination hr

theorem publicBatchWrapper86_f12615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 51) = a (.wire 79 7) * a (.virt 15511) := by
  have c40239 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40240 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40241 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_12
  simp only [← c40239, ← c40240, ← c40241] at e_648_12
  have hr := e_648_12
  linear_combination hr

theorem publicBatchWrapper86_f12616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 55) = a (.wire 79 7) * a (.virt 15512) := by
  have c40242 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40243 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40244 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_13
  simp only [← c40242, ← c40243, ← c40244] at e_648_13
  have hr := e_648_13
  linear_combination hr

theorem publicBatchWrapper86_f12617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 59) = a (.wire 79 7) * a (.virt 15513) := by
  have c40245 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40246 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40247 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_14
  simp only [← c40245, ← c40246, ← c40247] at e_648_14
  have hr := e_648_14
  linear_combination hr

theorem publicBatchWrapper86_f12618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 63) = a (.wire 79 7) * a (.virt 15514) := by
  have c40248 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40249 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40250 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_15
  simp only [← c40248, ← c40249, ← c40250] at e_648_15
  have hr := e_648_15
  linear_combination hr

theorem publicBatchWrapper86_f12619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 67) = a (.wire 79 7) * a (.virt 15516) := by
  have c40251 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40252 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40253 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_16
  simp only [← c40251, ← c40252, ← c40253] at e_648_16
  have hr := e_648_16
  linear_combination hr

theorem publicBatchWrapper86_f12620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 71) = a (.wire 79 7) * a (.virt 15517) := by
  have c40254 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40255 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40256 := (publicBatchWrapper86_copies1258 a h).1
  have e_648_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_17
  simp only [← c40254, ← c40255, ← c40256] at e_648_17
  have hr := e_648_17
  linear_combination hr

theorem publicBatchWrapper86_f12621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 75) = a (.wire 79 7) * a (.virt 15518) := by
  have c40257 := (publicBatchWrapper86_copies1258 a h).2.1
  have c40258 := (publicBatchWrapper86_copies1258 a h).2.2.1
  have c40259 := (publicBatchWrapper86_copies1258 a h).2.2.2.1
  have e_648_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_18
  simp only [← c40257, ← c40258, ← c40259] at e_648_18
  have hr := e_648_18
  linear_combination hr

theorem publicBatchWrapper86_f12622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 79) = a (.wire 79 7) * a (.virt 15519) := by
  have c40260 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.1
  have c40261 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.1
  have c40262 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.1
  have e_648_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_19
  simp only [← c40260, ← c40261, ← c40262] at e_648_19
  have hr := e_648_19
  linear_combination hr

theorem publicBatchWrapper86_f12623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 3) = a (.wire 79 7) * a (.virt 15521) := by
  have c40263 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.1
  have c40264 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.1
  have c40265 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.1
  have e_649_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_0
  simp only [← c40263, ← c40264, ← c40265] at e_649_0
  have hr := e_649_0
  linear_combination hr

theorem publicBatchWrapper86_f12624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 7) = a (.wire 79 7) * a (.virt 15522) := by
  have c40266 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40267 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40268 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_1
  simp only [← c40266, ← c40267, ← c40268] at e_649_1
  have hr := e_649_1
  linear_combination hr

theorem publicBatchWrapper86_f12625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 11) = a (.wire 79 7) * a (.virt 15523) := by
  have c40269 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40270 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40271 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_2
  simp only [← c40269, ← c40270, ← c40271] at e_649_2
  have hr := e_649_2
  linear_combination hr

theorem publicBatchWrapper86_f12626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 15) = a (.wire 79 7) * a (.virt 15524) := by
  have c40272 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40273 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40274 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_3
  simp only [← c40272, ← c40273, ← c40274] at e_649_3
  have hr := e_649_3
  linear_combination hr

theorem publicBatchWrapper86_f12627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 19) = a (.wire 79 7) * a (.virt 15526) := by
  have c40275 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40276 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40277 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_4
  simp only [← c40275, ← c40276, ← c40277] at e_649_4
  have hr := e_649_4
  linear_combination hr

theorem publicBatchWrapper86_f12628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 23) = a (.wire 79 7) * a (.virt 15527) := by
  have c40278 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40279 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40280 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_5
  simp only [← c40278, ← c40279, ← c40280] at e_649_5
  have hr := e_649_5
  linear_combination hr

theorem publicBatchWrapper86_f12629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 27) = a (.wire 79 7) * a (.virt 15528) := by
  have c40281 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40282 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40283 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_6
  simp only [← c40281, ← c40282, ← c40283] at e_649_6
  have hr := e_649_6
  linear_combination hr

theorem publicBatchWrapper86_f12630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 31) = a (.wire 79 7) * a (.virt 15529) := by
  have c40284 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40285 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40286 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_7
  simp only [← c40284, ← c40285, ← c40286] at e_649_7
  have hr := e_649_7
  linear_combination hr

theorem publicBatchWrapper86_f12631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 35) = a (.wire 79 7) * a (.virt 15531) := by
  have c40287 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40288 := (publicBatchWrapper86_copies1259 a h).1
  have c40289 := (publicBatchWrapper86_copies1259 a h).2.1
  have e_649_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_8
  simp only [← c40287, ← c40288, ← c40289] at e_649_8
  have hr := e_649_8
  linear_combination hr

theorem publicBatchWrapper86_f12632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 39) = a (.wire 79 7) * a (.virt 15532) := by
  have c40290 := (publicBatchWrapper86_copies1259 a h).2.2.1
  have c40291 := (publicBatchWrapper86_copies1259 a h).2.2.2.1
  have c40292 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.1
  have e_649_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_9
  simp only [← c40290, ← c40291, ← c40292] at e_649_9
  have hr := e_649_9
  linear_combination hr

theorem publicBatchWrapper86_f12633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 43) = a (.wire 79 7) * a (.virt 15533) := by
  have c40293 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.1
  have c40294 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.1
  have c40295 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.1
  have e_649_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_10
  simp only [← c40293, ← c40294, ← c40295] at e_649_10
  have hr := e_649_10
  linear_combination hr

theorem publicBatchWrapper86_f12634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 47) = a (.wire 79 7) * a (.virt 15534) := by
  have c40296 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.1
  have c40297 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.1
  have c40298 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_649_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_11
  simp only [← c40296, ← c40297, ← c40298] at e_649_11
  have hr := e_649_11
  linear_combination hr

theorem publicBatchWrapper86_f12635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 51) = a (.wire 79 7) * a (.virt 15536) := by
  have c40299 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40300 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40301 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_12
  simp only [← c40299, ← c40300, ← c40301] at e_649_12
  have hr := e_649_12
  linear_combination hr

theorem publicBatchWrapper86_f12636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 55) = a (.wire 79 7) * a (.virt 15537) := by
  have c40302 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40303 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40304 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_13
  simp only [← c40302, ← c40303, ← c40304] at e_649_13
  have hr := e_649_13
  linear_combination hr

theorem publicBatchWrapper86_f12637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 59) = a (.wire 79 7) * a (.virt 15538) := by
  have c40305 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40306 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40307 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_14
  simp only [← c40305, ← c40306, ← c40307] at e_649_14
  have hr := e_649_14
  linear_combination hr

theorem publicBatchWrapper86_f12638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 63) = a (.wire 79 7) * a (.virt 15539) := by
  have c40308 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40309 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40310 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_15
  simp only [← c40308, ← c40309, ← c40310] at e_649_15
  have hr := e_649_15
  linear_combination hr

theorem publicBatchWrapper86_f12639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 67) = a (.wire 79 7) * a (.virt 15541) := by
  have c40311 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40312 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40313 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_16
  simp only [← c40311, ← c40312, ← c40313] at e_649_16
  have hr := e_649_16
  linear_combination hr

theorem publicBatchWrapper86_f12640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 71) = a (.wire 79 7) * a (.virt 15542) := by
  have c40314 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40315 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40316 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_17
  simp only [← c40314, ← c40315, ← c40316] at e_649_17
  have hr := e_649_17
  linear_combination hr

theorem publicBatchWrapper86_f12641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 75) = a (.wire 79 7) * a (.virt 15543) := by
  have c40317 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40318 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40319 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_649_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_18
  simp only [← c40317, ← c40318, ← c40319] at e_649_18
  have hr := e_649_18
  linear_combination hr

theorem publicBatchWrapper86_f12642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 79) = a (.wire 79 7) * a (.virt 15544) := by
  have c40320 := (publicBatchWrapper86_copies1260 a h).1
  have c40321 := (publicBatchWrapper86_copies1260 a h).2.1
  have c40322 := (publicBatchWrapper86_copies1260 a h).2.2.1
  have e_649_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_19
  simp only [← c40320, ← c40321, ← c40322] at e_649_19
  have hr := e_649_19
  linear_combination hr

theorem publicBatchWrapper86_f12643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 3) = a (.wire 79 7) * a (.virt 15546) := by
  have c40323 := (publicBatchWrapper86_copies1260 a h).2.2.2.1
  have c40324 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.1
  have c40325 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.1
  have e_650_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_0
  simp only [← c40323, ← c40324, ← c40325] at e_650_0
  have hr := e_650_0
  linear_combination hr

theorem publicBatchWrapper86_f12644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 7) = a (.wire 79 7) * a (.virt 15547) := by
  have c40326 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.1
  have c40327 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.1
  have c40328 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.1
  have e_650_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_1
  simp only [← c40326, ← c40327, ← c40328] at e_650_1
  have hr := e_650_1
  linear_combination hr

theorem publicBatchWrapper86_f12645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 11) = a (.wire 79 7) * a (.virt 15548) := by
  have c40329 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.1
  have c40330 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40331 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_2
  simp only [← c40329, ← c40330, ← c40331] at e_650_2
  have hr := e_650_2
  linear_combination hr

theorem publicBatchWrapper86_f12646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 15) = a (.wire 79 7) * a (.virt 15549) := by
  have c40332 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40333 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40334 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_3
  simp only [← c40332, ← c40333, ← c40334] at e_650_3
  have hr := e_650_3
  linear_combination hr

theorem publicBatchWrapper86_f12647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 19) = a (.wire 79 7) * a (.virt 15551) := by
  have c40335 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40336 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40337 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_4
  simp only [← c40335, ← c40336, ← c40337] at e_650_4
  have hr := e_650_4
  linear_combination hr

theorem publicBatchWrapper86_f12648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 23) = a (.wire 79 7) * a (.virt 15552) := by
  have c40338 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40339 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40340 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_5
  simp only [← c40338, ← c40339, ← c40340] at e_650_5
  have hr := e_650_5
  linear_combination hr

theorem publicBatchWrapper86_f12649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 27) = a (.wire 79 7) * a (.virt 15553) := by
  have c40341 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40342 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40343 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_6
  simp only [← c40341, ← c40342, ← c40343] at e_650_6
  have hr := e_650_6
  linear_combination hr

theorem publicBatchWrapper86_f12650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 31) = a (.wire 79 7) * a (.virt 15554) := by
  have c40344 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40345 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40346 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_7
  simp only [← c40344, ← c40345, ← c40346] at e_650_7
  have hr := e_650_7
  linear_combination hr

theorem publicBatchWrapper86_f12651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 35) = a (.wire 79 7) * a (.virt 15556) := by
  have c40347 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40348 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40349 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_8
  simp only [← c40347, ← c40348, ← c40349] at e_650_8
  have hr := e_650_8
  linear_combination hr

theorem publicBatchWrapper86_f12652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 39) = a (.wire 79 7) * a (.virt 15557) := by
  have c40350 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40351 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40352 := (publicBatchWrapper86_copies1261 a h).1
  have e_650_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_9
  simp only [← c40350, ← c40351, ← c40352] at e_650_9
  have hr := e_650_9
  linear_combination hr

theorem publicBatchWrapper86_f12653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 43) = a (.wire 79 7) * a (.virt 15558) := by
  have c40353 := (publicBatchWrapper86_copies1261 a h).2.1
  have c40354 := (publicBatchWrapper86_copies1261 a h).2.2.1
  have c40355 := (publicBatchWrapper86_copies1261 a h).2.2.2.1
  have e_650_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_10
  simp only [← c40353, ← c40354, ← c40355] at e_650_10
  have hr := e_650_10
  linear_combination hr

theorem publicBatchWrapper86_f12654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 47) = a (.wire 79 7) * a (.virt 15559) := by
  have c40356 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.1
  have c40357 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.1
  have c40358 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.1
  have e_650_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_11
  simp only [← c40356, ← c40357, ← c40358] at e_650_11
  have hr := e_650_11
  linear_combination hr

theorem publicBatchWrapper86_f12655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 51) = a (.wire 79 7) * a (.virt 15561) := by
  have c40359 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.1
  have c40360 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.1
  have c40361 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.1
  have e_650_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_12
  simp only [← c40359, ← c40360, ← c40361] at e_650_12
  have hr := e_650_12
  linear_combination hr

theorem publicBatchWrapper86_f12656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 55) = a (.wire 79 7) * a (.virt 15562) := by
  have c40362 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40363 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40364 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_13
  simp only [← c40362, ← c40363, ← c40364] at e_650_13
  have hr := e_650_13
  linear_combination hr

theorem publicBatchWrapper86_f12657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 59) = a (.wire 79 7) * a (.virt 15563) := by
  have c40365 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40366 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40367 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_14
  simp only [← c40365, ← c40366, ← c40367] at e_650_14
  have hr := e_650_14
  linear_combination hr

theorem publicBatchWrapper86_f12658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 63) = a (.wire 79 7) * a (.virt 15564) := by
  have c40368 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40369 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40370 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_15
  simp only [← c40368, ← c40369, ← c40370] at e_650_15
  have hr := e_650_15
  linear_combination hr

theorem publicBatchWrapper86_f12659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 67) = a (.wire 79 7) * a (.virt 15566) := by
  have c40371 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40372 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40373 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_16
  simp only [← c40371, ← c40372, ← c40373] at e_650_16
  have hr := e_650_16
  linear_combination hr

theorem publicBatchWrapper86_f12660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 71) = a (.wire 79 7) * a (.virt 15567) := by
  have c40374 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40375 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40376 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_17
  simp only [← c40374, ← c40375, ← c40376] at e_650_17
  have hr := e_650_17
  linear_combination hr

theorem publicBatchWrapper86_f12661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 75) = a (.wire 79 7) * a (.virt 15568) := by
  have c40377 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40378 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40379 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_18
  simp only [← c40377, ← c40378, ← c40379] at e_650_18
  have hr := e_650_18
  linear_combination hr

theorem publicBatchWrapper86_f12662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 79) = a (.wire 79 7) * a (.virt 15569) := by
  have c40380 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40381 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40382 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_19
  simp only [← c40380, ← c40381, ← c40382] at e_650_19
  have hr := e_650_19
  linear_combination hr

theorem publicBatchWrapper86_f12663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 3) = a (.wire 79 43) * a (.virt 15611) := by
  have c40383 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40384 := (publicBatchWrapper86_copies1262 a h).1
  have c40385 := (publicBatchWrapper86_copies1262 a h).2.1
  have e_651_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_0
  simp only [← c40383, ← c40384, ← c40385] at e_651_0
  have hr := e_651_0
  linear_combination hr

theorem publicBatchWrapper86_f12664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 7) = a (.wire 79 43) * a (.virt 15612) := by
  have c40386 := (publicBatchWrapper86_copies1262 a h).2.2.1
  have c40387 := (publicBatchWrapper86_copies1262 a h).2.2.2.1
  have c40388 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.1
  have e_651_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_1
  simp only [← c40386, ← c40387, ← c40388] at e_651_1
  have hr := e_651_1
  linear_combination hr

theorem publicBatchWrapper86_f12665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 11) = a (.wire 79 43) * a (.virt 15613) := by
  have c40389 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.1
  have c40390 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.1
  have c40391 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.1
  have e_651_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_2
  simp only [← c40389, ← c40390, ← c40391] at e_651_2
  have hr := e_651_2
  linear_combination hr

theorem publicBatchWrapper86_f12666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 15) = a (.wire 79 43) * a (.virt 15614) := by
  have c40392 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.1
  have c40393 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.1
  have c40394 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_651_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_3
  simp only [← c40392, ← c40393, ← c40394] at e_651_3
  have hr := e_651_3
  linear_combination hr

theorem publicBatchWrapper86_f12667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 19) = a (.wire 79 43) * a (.virt 15616) := by
  have c40395 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40396 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40397 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_4
  simp only [← c40395, ← c40396, ← c40397] at e_651_4
  have hr := e_651_4
  linear_combination hr

theorem publicBatchWrapper86_f12668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 23) = a (.wire 79 43) * a (.virt 15617) := by
  have c40398 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40399 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40400 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_5
  simp only [← c40398, ← c40399, ← c40400] at e_651_5
  have hr := e_651_5
  linear_combination hr

theorem publicBatchWrapper86_f12669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 27) = a (.wire 79 43) * a (.virt 15618) := by
  have c40401 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40402 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40403 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_6
  simp only [← c40401, ← c40402, ← c40403] at e_651_6
  have hr := e_651_6
  linear_combination hr

theorem publicBatchWrapper86_f12670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 31) = a (.wire 79 43) * a (.virt 15619) := by
  have c40404 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40405 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40406 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_7
  simp only [← c40404, ← c40405, ← c40406] at e_651_7
  have hr := e_651_7
  linear_combination hr

theorem publicBatchWrapper86_f12671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 35) = a (.wire 79 43) * a (.virt 15621) := by
  have c40407 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40408 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40409 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_8
  simp only [← c40407, ← c40408, ← c40409] at e_651_8
  have hr := e_651_8
  linear_combination hr

theorem publicBatchWrapper86_f12672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 39) = a (.wire 79 43) * a (.virt 15622) := by
  have c40410 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40411 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40412 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_9
  simp only [← c40410, ← c40411, ← c40412] at e_651_9
  have hr := e_651_9
  linear_combination hr

theorem publicBatchWrapper86_f12673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 43) = a (.wire 79 43) * a (.virt 15623) := by
  have c40413 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40414 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40415 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_651_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_10
  simp only [← c40413, ← c40414, ← c40415] at e_651_10
  have hr := e_651_10
  linear_combination hr

theorem publicBatchWrapper86_f12674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 47) = a (.wire 79 43) * a (.virt 15624) := by
  have c40416 := (publicBatchWrapper86_copies1263 a h).1
  have c40417 := (publicBatchWrapper86_copies1263 a h).2.1
  have c40418 := (publicBatchWrapper86_copies1263 a h).2.2.1
  have e_651_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_11
  simp only [← c40416, ← c40417, ← c40418] at e_651_11
  have hr := e_651_11
  linear_combination hr

theorem publicBatchWrapper86_f12675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 51) = a (.wire 79 43) * a (.virt 15626) := by
  have c40419 := (publicBatchWrapper86_copies1263 a h).2.2.2.1
  have c40420 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.1
  have c40421 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.1
  have e_651_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_12
  simp only [← c40419, ← c40420, ← c40421] at e_651_12
  have hr := e_651_12
  linear_combination hr

theorem publicBatchWrapper86_f12676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 55) = a (.wire 79 43) * a (.virt 15627) := by
  have c40422 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.1
  have c40423 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.1
  have c40424 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.1
  have e_651_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_13
  simp only [← c40422, ← c40423, ← c40424] at e_651_13
  have hr := e_651_13
  linear_combination hr

theorem publicBatchWrapper86_f12677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 59) = a (.wire 79 43) * a (.virt 15628) := by
  have c40425 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.1
  have c40426 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40427 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_14
  simp only [← c40425, ← c40426, ← c40427] at e_651_14
  have hr := e_651_14
  linear_combination hr

theorem publicBatchWrapper86_f12678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 63) = a (.wire 79 43) * a (.virt 15629) := by
  have c40428 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40429 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40430 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_15
  simp only [← c40428, ← c40429, ← c40430] at e_651_15
  have hr := e_651_15
  linear_combination hr

theorem publicBatchWrapper86_f12679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 67) = a (.wire 79 43) * a (.virt 15631) := by
  have c40431 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40432 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40433 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_16
  simp only [← c40431, ← c40432, ← c40433] at e_651_16
  have hr := e_651_16
  linear_combination hr

theorem publicBatchWrapper86_f12680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 71) = a (.wire 79 43) * a (.virt 15632) := by
  have c40434 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40435 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40436 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_17
  simp only [← c40434, ← c40435, ← c40436] at e_651_17
  have hr := e_651_17
  linear_combination hr

theorem publicBatchWrapper86_f12681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 75) = a (.wire 79 43) * a (.virt 15633) := by
  have c40437 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40438 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40439 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_18
  simp only [← c40437, ← c40438, ← c40439] at e_651_18
  have hr := e_651_18
  linear_combination hr

theorem publicBatchWrapper86_f12682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 79) = a (.wire 79 43) * a (.virt 15634) := by
  have c40440 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40441 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40442 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_19
  simp only [← c40440, ← c40441, ← c40442] at e_651_19
  have hr := e_651_19
  linear_combination hr

theorem publicBatchWrapper86_f12683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 3) = a (.wire 79 43) * a (.virt 15636) := by
  have c40443 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40444 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40445 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_0
  simp only [← c40443, ← c40444, ← c40445] at e_652_0
  have hr := e_652_0
  linear_combination hr

theorem publicBatchWrapper86_f12684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 7) = a (.wire 79 43) * a (.virt 15637) := by
  have c40446 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40447 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40448 := (publicBatchWrapper86_copies1264 a h).1
  have e_652_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_1
  simp only [← c40446, ← c40447, ← c40448] at e_652_1
  have hr := e_652_1
  linear_combination hr

theorem publicBatchWrapper86_f12685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 11) = a (.wire 79 43) * a (.virt 15638) := by
  have c40449 := (publicBatchWrapper86_copies1264 a h).2.1
  have c40450 := (publicBatchWrapper86_copies1264 a h).2.2.1
  have c40451 := (publicBatchWrapper86_copies1264 a h).2.2.2.1
  have e_652_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_2
  simp only [← c40449, ← c40450, ← c40451] at e_652_2
  have hr := e_652_2
  linear_combination hr

theorem publicBatchWrapper86_f12686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 15) = a (.wire 79 43) * a (.virt 15639) := by
  have c40452 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.1
  have c40453 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.1
  have c40454 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.1
  have e_652_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_3
  simp only [← c40452, ← c40453, ← c40454] at e_652_3
  have hr := e_652_3
  linear_combination hr

theorem publicBatchWrapper86_f12687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 19) = a (.wire 79 43) * a (.virt 15641) := by
  have c40455 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.1
  have c40456 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.1
  have c40457 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.1
  have e_652_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_4
  simp only [← c40455, ← c40456, ← c40457] at e_652_4
  have hr := e_652_4
  linear_combination hr

theorem publicBatchWrapper86_f12688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 23) = a (.wire 79 43) * a (.virt 15642) := by
  have c40458 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40459 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40460 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_5
  simp only [← c40458, ← c40459, ← c40460] at e_652_5
  have hr := e_652_5
  linear_combination hr

theorem publicBatchWrapper86_f12689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 27) = a (.wire 79 43) * a (.virt 15643) := by
  have c40461 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40462 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40463 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_6
  simp only [← c40461, ← c40462, ← c40463] at e_652_6
  have hr := e_652_6
  linear_combination hr

theorem publicBatchWrapper86_f12690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 31) = a (.wire 79 43) * a (.virt 15644) := by
  have c40464 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40465 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40466 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_7
  simp only [← c40464, ← c40465, ← c40466] at e_652_7
  have hr := e_652_7
  linear_combination hr

theorem publicBatchWrapper86_f12691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 35) = a (.wire 79 43) * a (.virt 15646) := by
  have c40467 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40468 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40469 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_8
  simp only [← c40467, ← c40468, ← c40469] at e_652_8
  have hr := e_652_8
  linear_combination hr

theorem publicBatchWrapper86_f12692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 39) = a (.wire 79 43) * a (.virt 15647) := by
  have c40470 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40471 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40472 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_9
  simp only [← c40470, ← c40471, ← c40472] at e_652_9
  have hr := e_652_9
  linear_combination hr

theorem publicBatchWrapper86_f12693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 43) = a (.wire 79 43) * a (.virt 15648) := by
  have c40473 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40474 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40475 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_10
  simp only [← c40473, ← c40474, ← c40475] at e_652_10
  have hr := e_652_10
  linear_combination hr

theorem publicBatchWrapper86_f12694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 47) = a (.wire 79 43) * a (.virt 15649) := by
  have c40476 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40477 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40478 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_11
  simp only [← c40476, ← c40477, ← c40478] at e_652_11
  have hr := e_652_11
  linear_combination hr

theorem publicBatchWrapper86_f12695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 51) = a (.wire 79 43) * a (.virt 15651) := by
  have c40479 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40480 := (publicBatchWrapper86_copies1265 a h).1
  have c40481 := (publicBatchWrapper86_copies1265 a h).2.1
  have e_652_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_12
  simp only [← c40479, ← c40480, ← c40481] at e_652_12
  have hr := e_652_12
  linear_combination hr

theorem publicBatchWrapper86_f12696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 55) = a (.wire 79 43) * a (.virt 15652) := by
  have c40482 := (publicBatchWrapper86_copies1265 a h).2.2.1
  have c40483 := (publicBatchWrapper86_copies1265 a h).2.2.2.1
  have c40484 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.1
  have e_652_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_13
  simp only [← c40482, ← c40483, ← c40484] at e_652_13
  have hr := e_652_13
  linear_combination hr

theorem publicBatchWrapper86_f12697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 59) = a (.wire 79 43) * a (.virt 15653) := by
  have c40485 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.1
  have c40486 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.1
  have c40487 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.1
  have e_652_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_14
  simp only [← c40485, ← c40486, ← c40487] at e_652_14
  have hr := e_652_14
  linear_combination hr

theorem publicBatchWrapper86_f12698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 63) = a (.wire 79 43) * a (.virt 15654) := by
  have c40488 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.1
  have c40489 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.1
  have c40490 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_652_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_15
  simp only [← c40488, ← c40489, ← c40490] at e_652_15
  have hr := e_652_15
  linear_combination hr

theorem publicBatchWrapper86_f12699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 67) = a (.wire 79 43) * a (.virt 15656) := by
  have c40491 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40492 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40493 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_16
  simp only [← c40491, ← c40492, ← c40493] at e_652_16
  have hr := e_652_16
  linear_combination hr

theorem publicBatchWrapper86_f12700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 71) = a (.wire 79 43) * a (.virt 15657) := by
  have c40494 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40495 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40496 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_17
  simp only [← c40494, ← c40495, ← c40496] at e_652_17
  have hr := e_652_17
  linear_combination hr

theorem publicBatchWrapper86_f12701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 75) = a (.wire 79 43) * a (.virt 15658) := by
  have c40497 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40498 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40499 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_18
  simp only [← c40497, ← c40498, ← c40499] at e_652_18
  have hr := e_652_18
  linear_combination hr

theorem publicBatchWrapper86_f12702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 79) = a (.wire 79 43) * a (.virt 15659) := by
  have c40500 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40501 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40502 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_19
  simp only [← c40500, ← c40501, ← c40502] at e_652_19
  have hr := e_652_19
  linear_combination hr

theorem publicBatchWrapper86_f12703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 3) = a (.wire 79 43) * a (.virt 15661) := by
  have c40503 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40504 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40505 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_0
  simp only [← c40503, ← c40504, ← c40505] at e_653_0
  have hr := e_653_0
  linear_combination hr

theorem publicBatchWrapper86_f12704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 7) = a (.wire 79 43) * a (.virt 15662) := by
  have c40506 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40507 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40508 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_1
  simp only [← c40506, ← c40507, ← c40508] at e_653_1
  have hr := e_653_1
  linear_combination hr

theorem publicBatchWrapper86_f12705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 11) = a (.wire 79 43) * a (.virt 15663) := by
  have c40509 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40510 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40511 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_653_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_2
  simp only [← c40509, ← c40510, ← c40511] at e_653_2
  have hr := e_653_2
  linear_combination hr

theorem publicBatchWrapper86_f12706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 15) = a (.wire 79 43) * a (.virt 15664) := by
  have c40512 := (publicBatchWrapper86_copies1266 a h).1
  have c40513 := (publicBatchWrapper86_copies1266 a h).2.1
  have c40514 := (publicBatchWrapper86_copies1266 a h).2.2.1
  have e_653_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_3
  simp only [← c40512, ← c40513, ← c40514] at e_653_3
  have hr := e_653_3
  linear_combination hr

theorem publicBatchWrapper86_f12707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 19) = a (.wire 79 43) * a (.virt 15666) := by
  have c40515 := (publicBatchWrapper86_copies1266 a h).2.2.2.1
  have c40516 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.1
  have c40517 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.1
  have e_653_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_4
  simp only [← c40515, ← c40516, ← c40517] at e_653_4
  have hr := e_653_4
  linear_combination hr

theorem publicBatchWrapper86_f12708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 23) = a (.wire 79 43) * a (.virt 15667) := by
  have c40518 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.1
  have c40519 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.1
  have c40520 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.1
  have e_653_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_5
  simp only [← c40518, ← c40519, ← c40520] at e_653_5
  have hr := e_653_5
  linear_combination hr

theorem publicBatchWrapper86_f12709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 27) = a (.wire 79 43) * a (.virt 15668) := by
  have c40521 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.1
  have c40522 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40523 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_6
  simp only [← c40521, ← c40522, ← c40523] at e_653_6
  have hr := e_653_6
  linear_combination hr

theorem publicBatchWrapper86_f12710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 31) = a (.wire 79 43) * a (.virt 15669) := by
  have c40524 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40525 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40526 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_7
  simp only [← c40524, ← c40525, ← c40526] at e_653_7
  have hr := e_653_7
  linear_combination hr

end Plonky2Spec.Generated
