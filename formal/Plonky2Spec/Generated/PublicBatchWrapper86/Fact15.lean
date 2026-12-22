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

theorem publicBatchWrapper86_f14711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 35) = a (.wire 77 15) * a (.virt 15042) := by
  have c46527 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46528 := (publicBatchWrapper86_copies1454 a h).1
  have c46529 := (publicBatchWrapper86_copies1454 a h).2.1
  have e_753_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_8
  simp only [← c46527, ← c46528, ← c46529] at e_753_8
  have hr := e_753_8
  linear_combination hr

theorem publicBatchWrapper86_f14712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 39) = a (.wire 77 15) * a (.virt 15043) := by
  have c46530 := (publicBatchWrapper86_copies1454 a h).2.2.1
  have c46531 := (publicBatchWrapper86_copies1454 a h).2.2.2.1
  have c46532 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.1
  have e_753_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_9
  simp only [← c46530, ← c46531, ← c46532] at e_753_9
  have hr := e_753_9
  linear_combination hr

theorem publicBatchWrapper86_f14713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 43) = a (.wire 77 15) * a (.virt 15044) := by
  have c46533 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.1
  have c46534 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.1
  have c46535 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.1
  have e_753_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_10
  simp only [← c46533, ← c46534, ← c46535] at e_753_10
  have hr := e_753_10
  linear_combination hr

theorem publicBatchWrapper86_f14714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 47) = a (.wire 77 15) * a (.virt 15045) := by
  have c46536 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.1
  have c46537 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.1
  have c46538 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_753_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_11
  simp only [← c46536, ← c46537, ← c46538] at e_753_11
  have hr := e_753_11
  linear_combination hr

theorem publicBatchWrapper86_f14715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 51) = a (.wire 77 15) * a (.virt 15046) := by
  have c46539 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46540 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46541 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_12
  simp only [← c46539, ← c46540, ← c46541] at e_753_12
  have hr := e_753_12
  linear_combination hr

theorem publicBatchWrapper86_f14716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 55) = a (.wire 77 15) * a (.virt 15047) := by
  have c46542 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46543 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46544 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_13
  simp only [← c46542, ← c46543, ← c46544] at e_753_13
  have hr := e_753_13
  linear_combination hr

theorem publicBatchWrapper86_f14717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 59) = a (.wire 77 15) * a (.virt 15048) := by
  have c46545 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46546 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46547 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_14
  simp only [← c46545, ← c46546, ← c46547] at e_753_14
  have hr := e_753_14
  linear_combination hr

theorem publicBatchWrapper86_f14718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 63) = a (.wire 77 15) * a (.virt 15049) := by
  have c46548 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46549 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46550 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_15
  simp only [← c46548, ← c46549, ← c46550] at e_753_15
  have hr := e_753_15
  linear_combination hr

theorem publicBatchWrapper86_f14719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 67) = a (.wire 77 15) * a (.virt 15050) := by
  have c46551 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46552 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46553 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_16
  simp only [← c46551, ← c46552, ← c46553] at e_753_16
  have hr := e_753_16
  linear_combination hr

theorem publicBatchWrapper86_f14720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 71) = a (.wire 77 15) * a (.virt 15051) := by
  have c46554 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46555 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46556 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_17
  simp only [← c46554, ← c46555, ← c46556] at e_753_17
  have hr := e_753_17
  linear_combination hr

theorem publicBatchWrapper86_f14721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 75) = a (.wire 77 15) * a (.virt 15052) := by
  have c46557 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46558 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46559 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_753_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_18
  simp only [← c46557, ← c46558, ← c46559] at e_753_18
  have hr := e_753_18
  linear_combination hr

theorem publicBatchWrapper86_f14722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 79) = a (.wire 77 15) * a (.virt 15053) := by
  have c46560 := (publicBatchWrapper86_copies1455 a h).1
  have c46561 := (publicBatchWrapper86_copies1455 a h).2.1
  have c46562 := (publicBatchWrapper86_copies1455 a h).2.2.1
  have e_753_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_19
  simp only [← c46560, ← c46561, ← c46562] at e_753_19
  have hr := e_753_19
  linear_combination hr

theorem publicBatchWrapper86_f14723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 3) = a (.wire 77 15) * a (.virt 15054) := by
  have c46563 := (publicBatchWrapper86_copies1455 a h).2.2.2.1
  have c46564 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.1
  have c46565 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.1
  have e_754_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_0
  simp only [← c46563, ← c46564, ← c46565] at e_754_0
  have hr := e_754_0
  linear_combination hr

theorem publicBatchWrapper86_f14724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 7) = a (.wire 77 15) * a (.virt 15055) := by
  have c46566 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.1
  have c46567 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.1
  have c46568 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.1
  have e_754_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_1
  simp only [← c46566, ← c46567, ← c46568] at e_754_1
  have hr := e_754_1
  linear_combination hr

theorem publicBatchWrapper86_f14725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 11) = a (.wire 77 15) * a (.virt 15056) := by
  have c46569 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.1
  have c46570 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46571 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_2
  simp only [← c46569, ← c46570, ← c46571] at e_754_2
  have hr := e_754_2
  linear_combination hr

theorem publicBatchWrapper86_f14726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 15) = a (.wire 77 15) * a (.virt 15057) := by
  have c46572 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46573 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46574 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_3
  simp only [← c46572, ← c46573, ← c46574] at e_754_3
  have hr := e_754_3
  linear_combination hr

theorem publicBatchWrapper86_f14727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 19) = a (.wire 77 15) * a (.virt 15058) := by
  have c46575 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46576 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46577 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_4
  simp only [← c46575, ← c46576, ← c46577] at e_754_4
  have hr := e_754_4
  linear_combination hr

theorem publicBatchWrapper86_f14728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 23) = a (.wire 77 15) * a (.virt 15059) := by
  have c46578 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46579 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46580 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_5
  simp only [← c46578, ← c46579, ← c46580] at e_754_5
  have hr := e_754_5
  linear_combination hr

theorem publicBatchWrapper86_f14729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 27) = a (.wire 77 15) * a (.virt 15060) := by
  have c46581 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46582 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46583 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_6
  simp only [← c46581, ← c46582, ← c46583] at e_754_6
  have hr := e_754_6
  linear_combination hr

theorem publicBatchWrapper86_f14730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 31) = a (.wire 77 15) * a (.virt 15061) := by
  have c46584 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46585 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46586 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_7
  simp only [← c46584, ← c46585, ← c46586] at e_754_7
  have hr := e_754_7
  linear_combination hr

theorem publicBatchWrapper86_f14731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 35) = a (.wire 77 15) * a (.virt 15062) := by
  have c46587 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46588 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46589 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_8
  simp only [← c46587, ← c46588, ← c46589] at e_754_8
  have hr := e_754_8
  linear_combination hr

theorem publicBatchWrapper86_f14732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 39) = a (.wire 77 15) * a (.virt 15063) := by
  have c46590 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46591 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46592 := (publicBatchWrapper86_copies1456 a h).1
  have e_754_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_9
  simp only [← c46590, ← c46591, ← c46592] at e_754_9
  have hr := e_754_9
  linear_combination hr

theorem publicBatchWrapper86_f14733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 43) = a (.wire 77 15) * a (.virt 15064) := by
  have c46593 := (publicBatchWrapper86_copies1456 a h).2.1
  have c46594 := (publicBatchWrapper86_copies1456 a h).2.2.1
  have c46595 := (publicBatchWrapper86_copies1456 a h).2.2.2.1
  have e_754_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_10
  simp only [← c46593, ← c46594, ← c46595] at e_754_10
  have hr := e_754_10
  linear_combination hr

theorem publicBatchWrapper86_f14734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 47) = a (.wire 77 15) * a (.virt 15065) := by
  have c46596 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.1
  have c46597 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.1
  have c46598 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.1
  have e_754_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_11
  simp only [← c46596, ← c46597, ← c46598] at e_754_11
  have hr := e_754_11
  linear_combination hr

theorem publicBatchWrapper86_f14735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 51) = a (.wire 77 15) * a (.virt 15066) := by
  have c46599 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.1
  have c46600 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.1
  have c46601 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.1
  have e_754_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_12
  simp only [← c46599, ← c46600, ← c46601] at e_754_12
  have hr := e_754_12
  linear_combination hr

theorem publicBatchWrapper86_f14736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 55) = a (.wire 77 15) * a (.virt 15067) := by
  have c46602 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46603 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46604 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_13
  simp only [← c46602, ← c46603, ← c46604] at e_754_13
  have hr := e_754_13
  linear_combination hr

theorem publicBatchWrapper86_f14737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 59) = a (.wire 77 15) * a (.virt 15068) := by
  have c46605 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46606 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46607 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_14
  simp only [← c46605, ← c46606, ← c46607] at e_754_14
  have hr := e_754_14
  linear_combination hr

theorem publicBatchWrapper86_f14738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 63) = a (.wire 77 15) * a (.virt 15069) := by
  have c46608 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46609 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46610 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_15
  simp only [← c46608, ← c46609, ← c46610] at e_754_15
  have hr := e_754_15
  linear_combination hr

theorem publicBatchWrapper86_f14739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 67) = a (.wire 77 15) * a (.virt 15070) := by
  have c46611 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46612 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46613 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_16
  simp only [← c46611, ← c46612, ← c46613] at e_754_16
  have hr := e_754_16
  linear_combination hr

theorem publicBatchWrapper86_f14740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 71) = a (.wire 77 15) * a (.virt 15071) := by
  have c46614 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46615 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46616 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_17
  simp only [← c46614, ← c46615, ← c46616] at e_754_17
  have hr := e_754_17
  linear_combination hr

theorem publicBatchWrapper86_f14741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 75) = a (.wire 77 15) * a (.virt 15072) := by
  have c46617 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46618 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46619 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_18
  simp only [← c46617, ← c46618, ← c46619] at e_754_18
  have hr := e_754_18
  linear_combination hr

theorem publicBatchWrapper86_f14742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 79) = a (.wire 77 15) * a (.virt 15073) := by
  have c46620 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46621 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46622 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_19
  simp only [← c46620, ← c46621, ← c46622] at e_754_19
  have hr := e_754_19
  linear_combination hr

theorem publicBatchWrapper86_f14743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 3) = a (.wire 77 15) * a (.virt 15074) := by
  have c46623 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46624 := (publicBatchWrapper86_copies1457 a h).1
  have c46625 := (publicBatchWrapper86_copies1457 a h).2.1
  have e_755_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_0
  simp only [← c46623, ← c46624, ← c46625] at e_755_0
  have hr := e_755_0
  linear_combination hr

theorem publicBatchWrapper86_f14744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 7) = a (.wire 77 15) * a (.virt 15075) := by
  have c46626 := (publicBatchWrapper86_copies1457 a h).2.2.1
  have c46627 := (publicBatchWrapper86_copies1457 a h).2.2.2.1
  have c46628 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.1
  have e_755_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_1
  simp only [← c46626, ← c46627, ← c46628] at e_755_1
  have hr := e_755_1
  linear_combination hr

theorem publicBatchWrapper86_f14745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 11) = a (.wire 77 15) * a (.virt 15076) := by
  have c46629 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.1
  have c46630 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.1
  have c46631 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.1
  have e_755_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_2
  simp only [← c46629, ← c46630, ← c46631] at e_755_2
  have hr := e_755_2
  linear_combination hr

theorem publicBatchWrapper86_f14746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 15) = a (.wire 77 15) * a (.virt 15077) := by
  have c46632 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.1
  have c46633 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.1
  have c46634 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_755_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_3
  simp only [← c46632, ← c46633, ← c46634] at e_755_3
  have hr := e_755_3
  linear_combination hr

theorem publicBatchWrapper86_f14747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 19) = a (.wire 77 15) * a (.virt 15078) := by
  have c46635 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46636 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46637 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_4
  simp only [← c46635, ← c46636, ← c46637] at e_755_4
  have hr := e_755_4
  linear_combination hr

theorem publicBatchWrapper86_f14748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 23) = a (.wire 77 15) * a (.virt 15079) := by
  have c46638 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46639 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46640 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_5
  simp only [← c46638, ← c46639, ← c46640] at e_755_5
  have hr := e_755_5
  linear_combination hr

theorem publicBatchWrapper86_f14749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 27) = a (.wire 77 15) * a (.virt 15080) := by
  have c46641 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46642 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46643 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_6
  simp only [← c46641, ← c46642, ← c46643] at e_755_6
  have hr := e_755_6
  linear_combination hr

theorem publicBatchWrapper86_f14750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 31) = a (.wire 77 15) * a (.virt 15081) := by
  have c46644 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46645 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46646 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_7
  simp only [← c46644, ← c46645, ← c46646] at e_755_7
  have hr := e_755_7
  linear_combination hr

theorem publicBatchWrapper86_f14751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 35) = a (.wire 77 15) * a (.virt 15082) := by
  have c46647 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46648 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46649 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_8
  simp only [← c46647, ← c46648, ← c46649] at e_755_8
  have hr := e_755_8
  linear_combination hr

theorem publicBatchWrapper86_f14752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 39) = a (.wire 77 15) * a (.virt 15083) := by
  have c46650 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46651 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46652 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_9
  simp only [← c46650, ← c46651, ← c46652] at e_755_9
  have hr := e_755_9
  linear_combination hr

theorem publicBatchWrapper86_f14753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 43) = a (.wire 77 15) * a (.virt 15084) := by
  have c46653 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46654 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46655 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_755_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_10
  simp only [← c46653, ← c46654, ← c46655] at e_755_10
  have hr := e_755_10
  linear_combination hr

theorem publicBatchWrapper86_f14754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 47) = a (.wire 77 15) * a (.virt 15085) := by
  have c46656 := (publicBatchWrapper86_copies1458 a h).1
  have c46657 := (publicBatchWrapper86_copies1458 a h).2.1
  have c46658 := (publicBatchWrapper86_copies1458 a h).2.2.1
  have e_755_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_11
  simp only [← c46656, ← c46657, ← c46658] at e_755_11
  have hr := e_755_11
  linear_combination hr

theorem publicBatchWrapper86_f14755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 51) = a (.wire 77 15) * a (.virt 15086) := by
  have c46659 := (publicBatchWrapper86_copies1458 a h).2.2.2.1
  have c46660 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.1
  have c46661 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.1
  have e_755_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_12
  simp only [← c46659, ← c46660, ← c46661] at e_755_12
  have hr := e_755_12
  linear_combination hr

theorem publicBatchWrapper86_f14756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 55) = a (.wire 77 15) * a (.virt 15087) := by
  have c46662 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.1
  have c46663 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.1
  have c46664 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.1
  have e_755_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_13
  simp only [← c46662, ← c46663, ← c46664] at e_755_13
  have hr := e_755_13
  linear_combination hr

theorem publicBatchWrapper86_f14757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 59) = a (.wire 77 15) * a (.virt 15088) := by
  have c46665 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.1
  have c46666 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46667 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_14
  simp only [← c46665, ← c46666, ← c46667] at e_755_14
  have hr := e_755_14
  linear_combination hr

theorem publicBatchWrapper86_f14758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 63) = a (.wire 77 15) * a (.virt 15089) := by
  have c46668 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46669 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46670 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_15
  simp only [← c46668, ← c46669, ← c46670] at e_755_15
  have hr := e_755_15
  linear_combination hr

theorem publicBatchWrapper86_f14759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 67) = a (.wire 77 15) * a (.virt 15090) := by
  have c46671 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46672 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46673 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_16
  simp only [← c46671, ← c46672, ← c46673] at e_755_16
  have hr := e_755_16
  linear_combination hr

theorem publicBatchWrapper86_f14760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 71) = a (.wire 77 15) * a (.virt 15091) := by
  have c46674 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46675 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46676 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_17
  simp only [← c46674, ← c46675, ← c46676] at e_755_17
  have hr := e_755_17
  linear_combination hr

theorem publicBatchWrapper86_f14761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 75) = a (.wire 77 15) * a (.virt 15092) := by
  have c46677 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46678 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46679 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_18
  simp only [← c46677, ← c46678, ← c46679] at e_755_18
  have hr := e_755_18
  linear_combination hr

theorem publicBatchWrapper86_f14762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 79) = a (.wire 77 15) * a (.virt 15093) := by
  have c46680 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46681 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46682 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_19
  simp only [← c46680, ← c46681, ← c46682] at e_755_19
  have hr := e_755_19
  linear_combination hr

theorem publicBatchWrapper86_f14763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 3) = a (.wire 77 15) * a (.virt 15094) := by
  have c46683 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46684 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46685 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_0
  simp only [← c46683, ← c46684, ← c46685] at e_756_0
  have hr := e_756_0
  linear_combination hr

theorem publicBatchWrapper86_f14764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 7) = a (.wire 77 15) * a (.virt 15095) := by
  have c46686 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46687 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46688 := (publicBatchWrapper86_copies1459 a h).1
  have e_756_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_1
  simp only [← c46686, ← c46687, ← c46688] at e_756_1
  have hr := e_756_1
  linear_combination hr

theorem publicBatchWrapper86_f14765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 11) = a (.wire 77 15) * a (.virt 15096) := by
  have c46689 := (publicBatchWrapper86_copies1459 a h).2.1
  have c46690 := (publicBatchWrapper86_copies1459 a h).2.2.1
  have c46691 := (publicBatchWrapper86_copies1459 a h).2.2.2.1
  have e_756_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_2
  simp only [← c46689, ← c46690, ← c46691] at e_756_2
  have hr := e_756_2
  linear_combination hr

theorem publicBatchWrapper86_f14766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 15) = a (.wire 77 15) * a (.virt 15097) := by
  have c46692 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.1
  have c46693 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.1
  have c46694 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.1
  have e_756_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_3
  simp only [← c46692, ← c46693, ← c46694] at e_756_3
  have hr := e_756_3
  linear_combination hr

theorem publicBatchWrapper86_f14767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 19) = a (.wire 77 15) * a (.virt 15098) := by
  have c46695 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.1
  have c46696 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.1
  have c46697 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.1
  have e_756_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_4
  simp only [← c46695, ← c46696, ← c46697] at e_756_4
  have hr := e_756_4
  linear_combination hr

theorem publicBatchWrapper86_f14768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 23) = a (.wire 77 15) * a (.virt 15099) := by
  have c46698 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46699 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46700 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_5
  simp only [← c46698, ← c46699, ← c46700] at e_756_5
  have hr := e_756_5
  linear_combination hr

theorem publicBatchWrapper86_f14769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 27) = a (.wire 77 15) * a (.virt 15100) := by
  have c46701 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46702 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46703 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_6
  simp only [← c46701, ← c46702, ← c46703] at e_756_6
  have hr := e_756_6
  linear_combination hr

theorem publicBatchWrapper86_f14770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 31) = a (.wire 77 15) * a (.virt 15101) := by
  have c46704 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46705 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46706 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_7
  simp only [← c46704, ← c46705, ← c46706] at e_756_7
  have hr := e_756_7
  linear_combination hr

theorem publicBatchWrapper86_f14771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 35) = a (.wire 77 15) * a (.virt 15102) := by
  have c46707 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46708 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46709 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_8
  simp only [← c46707, ← c46708, ← c46709] at e_756_8
  have hr := e_756_8
  linear_combination hr

theorem publicBatchWrapper86_f14772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 39) = a (.wire 77 15) * a (.virt 15103) := by
  have c46710 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46711 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46712 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_9
  simp only [← c46710, ← c46711, ← c46712] at e_756_9
  have hr := e_756_9
  linear_combination hr

theorem publicBatchWrapper86_f14773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 43) = a (.wire 77 15) * a (.virt 15104) := by
  have c46713 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46714 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46715 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_10
  simp only [← c46713, ← c46714, ← c46715] at e_756_10
  have hr := e_756_10
  linear_combination hr

theorem publicBatchWrapper86_f14774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 47) = a (.wire 77 15) * a (.virt 15105) := by
  have c46716 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46717 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46718 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_11
  simp only [← c46716, ← c46717, ← c46718] at e_756_11
  have hr := e_756_11
  linear_combination hr

theorem publicBatchWrapper86_f14775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 51) = a (.wire 77 15) * a (.virt 15106) := by
  have c46719 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46720 := (publicBatchWrapper86_copies1460 a h).1
  have c46721 := (publicBatchWrapper86_copies1460 a h).2.1
  have e_756_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_12
  simp only [← c46719, ← c46720, ← c46721] at e_756_12
  have hr := e_756_12
  linear_combination hr

theorem publicBatchWrapper86_f14776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 55) = a (.wire 77 15) * a (.virt 15107) := by
  have c46722 := (publicBatchWrapper86_copies1460 a h).2.2.1
  have c46723 := (publicBatchWrapper86_copies1460 a h).2.2.2.1
  have c46724 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.1
  have e_756_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_13
  simp only [← c46722, ← c46723, ← c46724] at e_756_13
  have hr := e_756_13
  linear_combination hr

theorem publicBatchWrapper86_f14777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 59) = a (.wire 77 15) * a (.virt 15108) := by
  have c46725 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.1
  have c46726 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.1
  have c46727 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.1
  have e_756_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_14
  simp only [← c46725, ← c46726, ← c46727] at e_756_14
  have hr := e_756_14
  linear_combination hr

theorem publicBatchWrapper86_f14778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 63) = a (.wire 77 15) * a (.virt 15109) := by
  have c46728 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.1
  have c46729 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.1
  have c46730 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_756_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_15
  simp only [← c46728, ← c46729, ← c46730] at e_756_15
  have hr := e_756_15
  linear_combination hr

theorem publicBatchWrapper86_f14779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 67) = a (.wire 77 15) * a (.virt 15110) := by
  have c46731 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46732 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46733 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_16
  simp only [← c46731, ← c46732, ← c46733] at e_756_16
  have hr := e_756_16
  linear_combination hr

theorem publicBatchWrapper86_f14780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 71) = a (.wire 77 15) * a (.virt 15111) := by
  have c46734 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46735 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46736 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_17
  simp only [← c46734, ← c46735, ← c46736] at e_756_17
  have hr := e_756_17
  linear_combination hr

theorem publicBatchWrapper86_f14781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 75) = a (.wire 77 15) * a (.virt 15112) := by
  have c46737 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46738 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46739 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_18
  simp only [← c46737, ← c46738, ← c46739] at e_756_18
  have hr := e_756_18
  linear_combination hr

theorem publicBatchWrapper86_f14782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 79) = a (.wire 77 15) * a (.virt 15113) := by
  have c46740 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46741 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46742 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_19
  simp only [← c46740, ← c46741, ← c46742] at e_756_19
  have hr := e_756_19
  linear_combination hr

theorem publicBatchWrapper86_f14783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 3) = a (.wire 77 15) * a (.virt 15114) := by
  have c46743 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46744 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46745 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_0
  simp only [← c46743, ← c46744, ← c46745] at e_757_0
  have hr := e_757_0
  linear_combination hr

theorem publicBatchWrapper86_f14784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 7) = a (.wire 77 15) * a (.virt 15115) := by
  have c46746 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46747 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46748 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_1
  simp only [← c46746, ← c46747, ← c46748] at e_757_1
  have hr := e_757_1
  linear_combination hr

theorem publicBatchWrapper86_f14785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 11) = a (.wire 77 15) * a (.virt 15116) := by
  have c46749 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46750 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46751 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_757_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_2
  simp only [← c46749, ← c46750, ← c46751] at e_757_2
  have hr := e_757_2
  linear_combination hr

theorem publicBatchWrapper86_f14786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 15) = a (.wire 77 15) * a (.virt 15117) := by
  have c46752 := (publicBatchWrapper86_copies1461 a h).1
  have c46753 := (publicBatchWrapper86_copies1461 a h).2.1
  have c46754 := (publicBatchWrapper86_copies1461 a h).2.2.1
  have e_757_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_3
  simp only [← c46752, ← c46753, ← c46754] at e_757_3
  have hr := e_757_3
  linear_combination hr

theorem publicBatchWrapper86_f14787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 19) = a (.wire 77 15) * a (.virt 15118) := by
  have c46755 := (publicBatchWrapper86_copies1461 a h).2.2.2.1
  have c46756 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.1
  have c46757 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.1
  have e_757_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_4
  simp only [← c46755, ← c46756, ← c46757] at e_757_4
  have hr := e_757_4
  linear_combination hr

theorem publicBatchWrapper86_f14788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 23) = a (.wire 77 15) * a (.virt 15119) := by
  have c46758 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.1
  have c46759 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.1
  have c46760 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.1
  have e_757_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_5
  simp only [← c46758, ← c46759, ← c46760] at e_757_5
  have hr := e_757_5
  linear_combination hr

theorem publicBatchWrapper86_f14789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 27) = a (.wire 77 15) * a (.virt 15120) := by
  have c46761 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.1
  have c46762 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46763 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_6
  simp only [← c46761, ← c46762, ← c46763] at e_757_6
  have hr := e_757_6
  linear_combination hr

theorem publicBatchWrapper86_f14790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 31) = a (.wire 77 15) * a (.virt 15121) := by
  have c46764 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46765 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46766 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_7
  simp only [← c46764, ← c46765, ← c46766] at e_757_7
  have hr := e_757_7
  linear_combination hr

theorem publicBatchWrapper86_f14791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 35) = a (.wire 77 15) * a (.virt 15122) := by
  have c46767 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46768 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46769 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_8
  simp only [← c46767, ← c46768, ← c46769] at e_757_8
  have hr := e_757_8
  linear_combination hr

theorem publicBatchWrapper86_f14792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 39) = a (.wire 77 15) * a (.virt 15123) := by
  have c46770 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46771 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46772 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_9
  simp only [← c46770, ← c46771, ← c46772] at e_757_9
  have hr := e_757_9
  linear_combination hr

theorem publicBatchWrapper86_f14793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 43) = a (.wire 77 15) * a (.virt 15124) := by
  have c46773 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46774 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46775 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_10
  simp only [← c46773, ← c46774, ← c46775] at e_757_10
  have hr := e_757_10
  linear_combination hr

theorem publicBatchWrapper86_f14794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 47) = a (.wire 77 15) * a (.virt 15125) := by
  have c46776 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46777 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46778 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_11
  simp only [← c46776, ← c46777, ← c46778] at e_757_11
  have hr := e_757_11
  linear_combination hr

theorem publicBatchWrapper86_f14795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 51) = a (.wire 77 15) * a (.virt 15126) := by
  have c46779 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46780 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46781 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_12
  simp only [← c46779, ← c46780, ← c46781] at e_757_12
  have hr := e_757_12
  linear_combination hr

theorem publicBatchWrapper86_f14796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 55) = a (.wire 77 15) * a (.virt 15127) := by
  have c46782 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46783 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46784 := (publicBatchWrapper86_copies1462 a h).1
  have e_757_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_13
  simp only [← c46782, ← c46783, ← c46784] at e_757_13
  have hr := e_757_13
  linear_combination hr

theorem publicBatchWrapper86_f14797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 59) = a (.wire 77 15) * a (.virt 15128) := by
  have c46785 := (publicBatchWrapper86_copies1462 a h).2.1
  have c46786 := (publicBatchWrapper86_copies1462 a h).2.2.1
  have c46787 := (publicBatchWrapper86_copies1462 a h).2.2.2.1
  have e_757_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_14
  simp only [← c46785, ← c46786, ← c46787] at e_757_14
  have hr := e_757_14
  linear_combination hr

theorem publicBatchWrapper86_f14798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 63) = a (.wire 77 15) * a (.virt 15129) := by
  have c46788 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.1
  have c46789 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.1
  have c46790 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.1
  have e_757_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_15
  simp only [← c46788, ← c46789, ← c46790] at e_757_15
  have hr := e_757_15
  linear_combination hr

theorem publicBatchWrapper86_f14799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 67) = a (.wire 77 15) * a (.virt 15130) := by
  have c46791 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.1
  have c46792 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.1
  have c46793 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.1
  have e_757_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_16
  simp only [← c46791, ← c46792, ← c46793] at e_757_16
  have hr := e_757_16
  linear_combination hr

theorem publicBatchWrapper86_f14800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 71) = a (.wire 77 15) * a (.virt 15131) := by
  have c46794 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46795 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46796 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_17
  simp only [← c46794, ← c46795, ← c46796] at e_757_17
  have hr := e_757_17
  linear_combination hr

theorem publicBatchWrapper86_f14801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 75) = a (.wire 77 15) * a (.virt 15132) := by
  have c46797 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46798 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46799 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_18
  simp only [← c46797, ← c46798, ← c46799] at e_757_18
  have hr := e_757_18
  linear_combination hr

theorem publicBatchWrapper86_f14802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 79) = a (.wire 77 15) * a (.virt 15133) := by
  have c46800 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46801 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46802 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_19
  simp only [← c46800, ← c46801, ← c46802] at e_757_19
  have hr := e_757_19
  linear_combination hr

theorem publicBatchWrapper86_f14803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 3) = a (.wire 77 15) * a (.virt 15134) := by
  have c46803 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46804 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46805 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_0
  simp only [← c46803, ← c46804, ← c46805] at e_758_0
  have hr := e_758_0
  linear_combination hr

theorem publicBatchWrapper86_f14804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 7) = a (.wire 77 15) * a (.virt 15135) := by
  have c46806 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46807 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46808 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_1
  simp only [← c46806, ← c46807, ← c46808] at e_758_1
  have hr := e_758_1
  linear_combination hr

theorem publicBatchWrapper86_f14805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 11) = a (.wire 77 15) * a (.virt 15136) := by
  have c46809 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46810 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46811 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_2
  simp only [← c46809, ← c46810, ← c46811] at e_758_2
  have hr := e_758_2
  linear_combination hr

theorem publicBatchWrapper86_f14806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 15) = a (.wire 77 15) * a (.virt 15137) := by
  have c46812 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46813 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46814 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_3
  simp only [← c46812, ← c46813, ← c46814] at e_758_3
  have hr := e_758_3
  linear_combination hr

theorem publicBatchWrapper86_f14807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 19) = a (.wire 77 15) * a (.virt 15138) := by
  have c46815 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46816 := (publicBatchWrapper86_copies1463 a h).1
  have c46817 := (publicBatchWrapper86_copies1463 a h).2.1
  have e_758_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_4
  simp only [← c46815, ← c46816, ← c46817] at e_758_4
  have hr := e_758_4
  linear_combination hr

theorem publicBatchWrapper86_f14808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 23) = a (.wire 77 15) * a (.virt 15139) := by
  have c46818 := (publicBatchWrapper86_copies1463 a h).2.2.1
  have c46819 := (publicBatchWrapper86_copies1463 a h).2.2.2.1
  have c46820 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.1
  have e_758_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_5
  simp only [← c46818, ← c46819, ← c46820] at e_758_5
  have hr := e_758_5
  linear_combination hr

theorem publicBatchWrapper86_f14809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 27) = a (.wire 77 15) * a (.virt 15140) := by
  have c46821 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.1
  have c46822 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.1
  have c46823 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.1
  have e_758_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_6
  simp only [← c46821, ← c46822, ← c46823] at e_758_6
  have hr := e_758_6
  linear_combination hr

theorem publicBatchWrapper86_f14810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 31) = a (.wire 77 15) * a (.virt 15141) := by
  have c46824 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.1
  have c46825 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.1
  have c46826 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_758_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_7
  simp only [← c46824, ← c46825, ← c46826] at e_758_7
  have hr := e_758_7
  linear_combination hr

theorem publicBatchWrapper86_f14811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 35) = a (.wire 77 15) * a (.virt 15142) := by
  have c46827 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46828 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46829 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_8
  simp only [← c46827, ← c46828, ← c46829] at e_758_8
  have hr := e_758_8
  linear_combination hr

theorem publicBatchWrapper86_f14812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 39) = a (.wire 77 15) * a (.virt 15143) := by
  have c46830 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46831 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46832 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_9
  simp only [← c46830, ← c46831, ← c46832] at e_758_9
  have hr := e_758_9
  linear_combination hr

theorem publicBatchWrapper86_f14813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 43) = a (.wire 77 15) * a (.virt 15144) := by
  have c46833 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46834 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46835 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_10
  simp only [← c46833, ← c46834, ← c46835] at e_758_10
  have hr := e_758_10
  linear_combination hr

theorem publicBatchWrapper86_f14814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 47) = a (.wire 77 15) * a (.virt 15145) := by
  have c46836 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46837 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46838 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_11
  simp only [← c46836, ← c46837, ← c46838] at e_758_11
  have hr := e_758_11
  linear_combination hr

theorem publicBatchWrapper86_f14815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 51) = a (.wire 77 15) * a (.virt 15146) := by
  have c46839 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46840 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46841 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_12
  simp only [← c46839, ← c46840, ← c46841] at e_758_12
  have hr := e_758_12
  linear_combination hr

theorem publicBatchWrapper86_f14816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 55) = a (.wire 77 15) * a (.virt 15147) := by
  have c46842 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46843 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46844 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_13
  simp only [← c46842, ← c46843, ← c46844] at e_758_13
  have hr := e_758_13
  linear_combination hr

theorem publicBatchWrapper86_f14817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 59) = a (.wire 77 15) * a (.virt 15148) := by
  have c46845 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46846 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46847 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_758_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_14
  simp only [← c46845, ← c46846, ← c46847] at e_758_14
  have hr := e_758_14
  linear_combination hr

theorem publicBatchWrapper86_f14818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 63) = a (.wire 77 15) * a (.virt 15149) := by
  have c46848 := (publicBatchWrapper86_copies1464 a h).1
  have c46849 := (publicBatchWrapper86_copies1464 a h).2.1
  have c46850 := (publicBatchWrapper86_copies1464 a h).2.2.1
  have e_758_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_15
  simp only [← c46848, ← c46849, ← c46850] at e_758_15
  have hr := e_758_15
  linear_combination hr

theorem publicBatchWrapper86_f14819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 67) = a (.wire 77 15) * a (.virt 15150) := by
  have c46851 := (publicBatchWrapper86_copies1464 a h).2.2.2.1
  have c46852 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.1
  have c46853 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.1
  have e_758_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_16
  simp only [← c46851, ← c46852, ← c46853] at e_758_16
  have hr := e_758_16
  linear_combination hr

theorem publicBatchWrapper86_f14820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 71) = a (.wire 77 15) * a (.virt 15151) := by
  have c46854 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.1
  have c46855 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.1
  have c46856 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.1
  have e_758_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_17
  simp only [← c46854, ← c46855, ← c46856] at e_758_17
  have hr := e_758_17
  linear_combination hr

theorem publicBatchWrapper86_f14821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 75) = a (.wire 77 15) * a (.virt 15152) := by
  have c46857 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.1
  have c46858 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46859 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_18
  simp only [← c46857, ← c46858, ← c46859] at e_758_18
  have hr := e_758_18
  linear_combination hr

theorem publicBatchWrapper86_f14822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 79) = a (.wire 77 15) * a (.virt 15153) := by
  have c46860 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46861 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46862 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_19
  simp only [← c46860, ← c46861, ← c46862] at e_758_19
  have hr := e_758_19
  linear_combination hr

theorem publicBatchWrapper86_f14823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 3) = a (.wire 77 15) * a (.virt 15154) := by
  have c46863 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46864 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46865 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_0
  simp only [← c46863, ← c46864, ← c46865] at e_759_0
  have hr := e_759_0
  linear_combination hr

theorem publicBatchWrapper86_f14824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 7) = a (.wire 77 15) * a (.virt 15155) := by
  have c46866 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46867 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46868 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_1
  simp only [← c46866, ← c46867, ← c46868] at e_759_1
  have hr := e_759_1
  linear_combination hr

theorem publicBatchWrapper86_f14825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 11) = a (.wire 77 15) * a (.virt 15156) := by
  have c46869 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46870 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46871 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_2
  simp only [← c46869, ← c46870, ← c46871] at e_759_2
  have hr := e_759_2
  linear_combination hr

theorem publicBatchWrapper86_f14826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 15) = a (.wire 77 15) * a (.virt 15157) := by
  have c46872 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46873 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46874 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_3
  simp only [← c46872, ← c46873, ← c46874] at e_759_3
  have hr := e_759_3
  linear_combination hr

theorem publicBatchWrapper86_f14827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 19) = a (.wire 77 15) * a (.virt 15158) := by
  have c46875 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46876 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46877 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_4
  simp only [← c46875, ← c46876, ← c46877] at e_759_4
  have hr := e_759_4
  linear_combination hr

theorem publicBatchWrapper86_f14828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 23) = a (.wire 77 15) * a (.virt 15159) := by
  have c46878 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46879 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46880 := (publicBatchWrapper86_copies1465 a h).1
  have e_759_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_5
  simp only [← c46878, ← c46879, ← c46880] at e_759_5
  have hr := e_759_5
  linear_combination hr

theorem publicBatchWrapper86_f14829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 27) = a (.wire 77 15) * a (.virt 15160) := by
  have c46881 := (publicBatchWrapper86_copies1465 a h).2.1
  have c46882 := (publicBatchWrapper86_copies1465 a h).2.2.1
  have c46883 := (publicBatchWrapper86_copies1465 a h).2.2.2.1
  have e_759_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_6
  simp only [← c46881, ← c46882, ← c46883] at e_759_6
  have hr := e_759_6
  linear_combination hr

theorem publicBatchWrapper86_f14830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 31) = a (.wire 77 15) * a (.virt 15161) := by
  have c46884 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.1
  have c46885 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.1
  have c46886 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.1
  have e_759_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_7
  simp only [← c46884, ← c46885, ← c46886] at e_759_7
  have hr := e_759_7
  linear_combination hr

theorem publicBatchWrapper86_f14831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 35) = a (.wire 77 15) * a (.virt 15162) := by
  have c46887 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.1
  have c46888 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.1
  have c46889 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.1
  have e_759_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_8
  simp only [← c46887, ← c46888, ← c46889] at e_759_8
  have hr := e_759_8
  linear_combination hr

theorem publicBatchWrapper86_f14832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 39) = a (.wire 77 15) * a (.virt 15163) := by
  have c46890 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46891 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46892 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_9
  simp only [← c46890, ← c46891, ← c46892] at e_759_9
  have hr := e_759_9
  linear_combination hr

theorem publicBatchWrapper86_f14833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 43) = a (.wire 77 15) * a (.virt 15164) := by
  have c46893 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46894 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46895 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_10
  simp only [← c46893, ← c46894, ← c46895] at e_759_10
  have hr := e_759_10
  linear_combination hr

theorem publicBatchWrapper86_f14834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 47) = a (.wire 77 15) * a (.virt 15165) := by
  have c46896 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46897 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46898 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_11
  simp only [← c46896, ← c46897, ← c46898] at e_759_11
  have hr := e_759_11
  linear_combination hr

theorem publicBatchWrapper86_f14835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 51) = a (.wire 77 15) * a (.virt 15166) := by
  have c46899 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46900 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46901 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_12
  simp only [← c46899, ← c46900, ← c46901] at e_759_12
  have hr := e_759_12
  linear_combination hr

theorem publicBatchWrapper86_f14836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 55) = a (.wire 77 15) * a (.virt 15167) := by
  have c46902 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46903 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46904 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_13
  simp only [← c46902, ← c46903, ← c46904] at e_759_13
  have hr := e_759_13
  linear_combination hr

theorem publicBatchWrapper86_f14837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 59) = a (.wire 77 15) * a (.virt 15168) := by
  have c46905 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46906 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46907 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_14
  simp only [← c46905, ← c46906, ← c46907] at e_759_14
  have hr := e_759_14
  linear_combination hr

theorem publicBatchWrapper86_f14838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 63) = a (.wire 77 15) * a (.virt 15169) := by
  have c46908 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46909 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46910 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_15
  simp only [← c46908, ← c46909, ← c46910] at e_759_15
  have hr := e_759_15
  linear_combination hr

theorem publicBatchWrapper86_f14839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 67) = a (.wire 77 51) * a (.virt 15210) := by
  have c46911 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46912 := (publicBatchWrapper86_copies1466 a h).1
  have c46913 := (publicBatchWrapper86_copies1466 a h).2.1
  have e_759_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_16
  simp only [← c46911, ← c46912, ← c46913] at e_759_16
  have hr := e_759_16
  linear_combination hr

theorem publicBatchWrapper86_f14840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 71) = a (.wire 77 51) * a (.virt 15211) := by
  have c46914 := (publicBatchWrapper86_copies1466 a h).2.2.1
  have c46915 := (publicBatchWrapper86_copies1466 a h).2.2.2.1
  have c46916 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.1
  have e_759_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_17
  simp only [← c46914, ← c46915, ← c46916] at e_759_17
  have hr := e_759_17
  linear_combination hr

theorem publicBatchWrapper86_f14841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 75) = a (.wire 77 51) * a (.virt 15212) := by
  have c46917 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.1
  have c46918 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.1
  have c46919 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.1
  have e_759_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_18
  simp only [← c46917, ← c46918, ← c46919] at e_759_18
  have hr := e_759_18
  linear_combination hr

theorem publicBatchWrapper86_f14842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 79) = a (.wire 77 51) * a (.virt 15213) := by
  have c46920 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.1
  have c46921 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.1
  have c46922 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_759_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_19
  simp only [← c46920, ← c46921, ← c46922] at e_759_19
  have hr := e_759_19
  linear_combination hr

theorem publicBatchWrapper86_f14843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 3) = a (.wire 77 51) * a (.virt 15214) := by
  have c46923 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46924 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46925 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_0
  simp only [← c46923, ← c46924, ← c46925] at e_760_0
  have hr := e_760_0
  linear_combination hr

theorem publicBatchWrapper86_f14844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 7) = a (.wire 77 51) * a (.virt 15215) := by
  have c46926 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46927 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46928 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_1
  simp only [← c46926, ← c46927, ← c46928] at e_760_1
  have hr := e_760_1
  linear_combination hr

theorem publicBatchWrapper86_f14845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 11) = a (.wire 77 51) * a (.virt 15216) := by
  have c46929 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46930 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46931 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_2
  simp only [← c46929, ← c46930, ← c46931] at e_760_2
  have hr := e_760_2
  linear_combination hr

theorem publicBatchWrapper86_f14846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 15) = a (.wire 77 51) * a (.virt 15217) := by
  have c46932 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46933 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46934 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_3
  simp only [← c46932, ← c46933, ← c46934] at e_760_3
  have hr := e_760_3
  linear_combination hr

theorem publicBatchWrapper86_f14847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 19) = a (.wire 77 51) * a (.virt 15218) := by
  have c46935 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46936 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46937 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_4
  simp only [← c46935, ← c46936, ← c46937] at e_760_4
  have hr := e_760_4
  linear_combination hr

theorem publicBatchWrapper86_f14848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 23) = a (.wire 77 51) * a (.virt 15219) := by
  have c46938 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46939 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46940 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_5
  simp only [← c46938, ← c46939, ← c46940] at e_760_5
  have hr := e_760_5
  linear_combination hr

theorem publicBatchWrapper86_f14849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 27) = a (.wire 77 51) * a (.virt 15220) := by
  have c46941 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46942 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46943 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_760_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_6
  simp only [← c46941, ← c46942, ← c46943] at e_760_6
  have hr := e_760_6
  linear_combination hr

theorem publicBatchWrapper86_f14850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 31) = a (.wire 77 51) * a (.virt 15221) := by
  have c46944 := (publicBatchWrapper86_copies1467 a h).1
  have c46945 := (publicBatchWrapper86_copies1467 a h).2.1
  have c46946 := (publicBatchWrapper86_copies1467 a h).2.2.1
  have e_760_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_7
  simp only [← c46944, ← c46945, ← c46946] at e_760_7
  have hr := e_760_7
  linear_combination hr

theorem publicBatchWrapper86_f14851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 35) = a (.wire 77 51) * a (.virt 15222) := by
  have c46947 := (publicBatchWrapper86_copies1467 a h).2.2.2.1
  have c46948 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.1
  have c46949 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.1
  have e_760_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_8
  simp only [← c46947, ← c46948, ← c46949] at e_760_8
  have hr := e_760_8
  linear_combination hr

theorem publicBatchWrapper86_f14852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 39) = a (.wire 77 51) * a (.virt 15223) := by
  have c46950 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.1
  have c46951 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.1
  have c46952 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.1
  have e_760_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_9
  simp only [← c46950, ← c46951, ← c46952] at e_760_9
  have hr := e_760_9
  linear_combination hr

theorem publicBatchWrapper86_f14853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 43) = a (.wire 77 51) * a (.virt 15224) := by
  have c46953 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.1
  have c46954 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46955 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_10
  simp only [← c46953, ← c46954, ← c46955] at e_760_10
  have hr := e_760_10
  linear_combination hr

theorem publicBatchWrapper86_f14854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 47) = a (.wire 77 51) * a (.virt 15225) := by
  have c46956 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46957 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46958 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_11
  simp only [← c46956, ← c46957, ← c46958] at e_760_11
  have hr := e_760_11
  linear_combination hr

theorem publicBatchWrapper86_f14855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 51) = a (.wire 77 51) * a (.virt 15226) := by
  have c46959 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46960 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46961 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_12
  simp only [← c46959, ← c46960, ← c46961] at e_760_12
  have hr := e_760_12
  linear_combination hr

theorem publicBatchWrapper86_f14856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 55) = a (.wire 77 51) * a (.virt 15227) := by
  have c46962 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46963 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46964 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_13
  simp only [← c46962, ← c46963, ← c46964] at e_760_13
  have hr := e_760_13
  linear_combination hr

theorem publicBatchWrapper86_f14857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 59) = a (.wire 77 51) * a (.virt 15228) := by
  have c46965 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46966 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46967 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_14
  simp only [← c46965, ← c46966, ← c46967] at e_760_14
  have hr := e_760_14
  linear_combination hr

theorem publicBatchWrapper86_f14858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 63) = a (.wire 77 51) * a (.virt 15229) := by
  have c46968 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46969 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46970 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_15
  simp only [← c46968, ← c46969, ← c46970] at e_760_15
  have hr := e_760_15
  linear_combination hr

theorem publicBatchWrapper86_f14859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 67) = a (.wire 77 51) * a (.virt 15230) := by
  have c46971 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46972 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46973 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_16
  simp only [← c46971, ← c46972, ← c46973] at e_760_16
  have hr := e_760_16
  linear_combination hr

theorem publicBatchWrapper86_f14860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 71) = a (.wire 77 51) * a (.virt 15231) := by
  have c46974 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46975 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46976 := (publicBatchWrapper86_copies1468 a h).1
  have e_760_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_17
  simp only [← c46974, ← c46975, ← c46976] at e_760_17
  have hr := e_760_17
  linear_combination hr

theorem publicBatchWrapper86_f14861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 75) = a (.wire 77 51) * a (.virt 15232) := by
  have c46977 := (publicBatchWrapper86_copies1468 a h).2.1
  have c46978 := (publicBatchWrapper86_copies1468 a h).2.2.1
  have c46979 := (publicBatchWrapper86_copies1468 a h).2.2.2.1
  have e_760_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_18
  simp only [← c46977, ← c46978, ← c46979] at e_760_18
  have hr := e_760_18
  linear_combination hr

theorem publicBatchWrapper86_f14862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 79) = a (.wire 77 51) * a (.virt 15233) := by
  have c46980 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.1
  have c46981 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.1
  have c46982 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.1
  have e_760_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_19
  simp only [← c46980, ← c46981, ← c46982] at e_760_19
  have hr := e_760_19
  linear_combination hr

theorem publicBatchWrapper86_f14863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 3) = a (.wire 77 51) * a (.virt 15234) := by
  have c46983 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.1
  have c46984 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.1
  have c46985 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.1
  have e_761_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_0
  simp only [← c46983, ← c46984, ← c46985] at e_761_0
  have hr := e_761_0
  linear_combination hr

theorem publicBatchWrapper86_f14864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 7) = a (.wire 77 51) * a (.virt 15235) := by
  have c46986 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46987 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46988 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_1
  simp only [← c46986, ← c46987, ← c46988] at e_761_1
  have hr := e_761_1
  linear_combination hr

theorem publicBatchWrapper86_f14865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 11) = a (.wire 77 51) * a (.virt 15236) := by
  have c46989 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46990 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46991 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_2
  simp only [← c46989, ← c46990, ← c46991] at e_761_2
  have hr := e_761_2
  linear_combination hr

theorem publicBatchWrapper86_f14866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 15) = a (.wire 77 51) * a (.virt 15237) := by
  have c46992 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46993 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46994 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_3
  simp only [← c46992, ← c46993, ← c46994] at e_761_3
  have hr := e_761_3
  linear_combination hr

theorem publicBatchWrapper86_f14867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 19) = a (.wire 77 51) * a (.virt 15238) := by
  have c46995 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46996 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46997 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_4
  simp only [← c46995, ← c46996, ← c46997] at e_761_4
  have hr := e_761_4
  linear_combination hr

theorem publicBatchWrapper86_f14868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 23) = a (.wire 77 51) * a (.virt 15239) := by
  have c46998 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46999 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47000 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_5
  simp only [← c46998, ← c46999, ← c47000] at e_761_5
  have hr := e_761_5
  linear_combination hr

theorem publicBatchWrapper86_f14869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 27) = a (.wire 77 51) * a (.virt 15240) := by
  have c47001 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47002 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47003 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_6
  simp only [← c47001, ← c47002, ← c47003] at e_761_6
  have hr := e_761_6
  linear_combination hr

theorem publicBatchWrapper86_f14870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 31) = a (.wire 77 51) * a (.virt 15241) := by
  have c47004 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47005 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47006 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_7
  simp only [← c47004, ← c47005, ← c47006] at e_761_7
  have hr := e_761_7
  linear_combination hr

theorem publicBatchWrapper86_f14871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 35) = a (.wire 77 51) * a (.virt 15242) := by
  have c47007 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47008 := (publicBatchWrapper86_copies1469 a h).1
  have c47009 := (publicBatchWrapper86_copies1469 a h).2.1
  have e_761_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_8
  simp only [← c47007, ← c47008, ← c47009] at e_761_8
  have hr := e_761_8
  linear_combination hr

theorem publicBatchWrapper86_f14872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 39) = a (.wire 77 51) * a (.virt 15243) := by
  have c47010 := (publicBatchWrapper86_copies1469 a h).2.2.1
  have c47011 := (publicBatchWrapper86_copies1469 a h).2.2.2.1
  have c47012 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.1
  have e_761_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_9
  simp only [← c47010, ← c47011, ← c47012] at e_761_9
  have hr := e_761_9
  linear_combination hr

theorem publicBatchWrapper86_f14873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 43) = a (.wire 77 51) * a (.virt 15244) := by
  have c47013 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.1
  have c47014 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.1
  have c47015 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.1
  have e_761_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_10
  simp only [← c47013, ← c47014, ← c47015] at e_761_10
  have hr := e_761_10
  linear_combination hr

theorem publicBatchWrapper86_f14874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 47) = a (.wire 77 51) * a (.virt 15245) := by
  have c47016 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.1
  have c47017 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.1
  have c47018 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_761_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_11
  simp only [← c47016, ← c47017, ← c47018] at e_761_11
  have hr := e_761_11
  linear_combination hr

theorem publicBatchWrapper86_f14875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 51) = a (.wire 77 51) * a (.virt 15246) := by
  have c47019 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47020 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47021 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_12
  simp only [← c47019, ← c47020, ← c47021] at e_761_12
  have hr := e_761_12
  linear_combination hr

theorem publicBatchWrapper86_f14876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 55) = a (.wire 77 51) * a (.virt 15247) := by
  have c47022 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47023 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47024 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_13
  simp only [← c47022, ← c47023, ← c47024] at e_761_13
  have hr := e_761_13
  linear_combination hr

theorem publicBatchWrapper86_f14877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 59) = a (.wire 77 51) * a (.virt 15248) := by
  have c47025 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47026 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47027 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_14
  simp only [← c47025, ← c47026, ← c47027] at e_761_14
  have hr := e_761_14
  linear_combination hr

theorem publicBatchWrapper86_f14878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 63) = a (.wire 77 51) * a (.virt 15249) := by
  have c47028 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47029 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47030 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_15
  simp only [← c47028, ← c47029, ← c47030] at e_761_15
  have hr := e_761_15
  linear_combination hr

theorem publicBatchWrapper86_f14879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 67) = a (.wire 77 51) * a (.virt 15250) := by
  have c47031 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47032 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47033 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_16
  simp only [← c47031, ← c47032, ← c47033] at e_761_16
  have hr := e_761_16
  linear_combination hr

theorem publicBatchWrapper86_f14880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 71) = a (.wire 77 51) * a (.virt 15251) := by
  have c47034 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47035 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47036 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_17
  simp only [← c47034, ← c47035, ← c47036] at e_761_17
  have hr := e_761_17
  linear_combination hr

theorem publicBatchWrapper86_f14881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 75) = a (.wire 77 51) * a (.virt 15252) := by
  have c47037 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47038 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47039 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_761_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_18
  simp only [← c47037, ← c47038, ← c47039] at e_761_18
  have hr := e_761_18
  linear_combination hr

theorem publicBatchWrapper86_f14882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 79) = a (.wire 77 51) * a (.virt 15253) := by
  have c47040 := (publicBatchWrapper86_copies1470 a h).1
  have c47041 := (publicBatchWrapper86_copies1470 a h).2.1
  have c47042 := (publicBatchWrapper86_copies1470 a h).2.2.1
  have e_761_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_19
  simp only [← c47040, ← c47041, ← c47042] at e_761_19
  have hr := e_761_19
  linear_combination hr

theorem publicBatchWrapper86_f14883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 3) = a (.wire 77 51) * a (.virt 15254) := by
  have c47043 := (publicBatchWrapper86_copies1470 a h).2.2.2.1
  have c47044 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.1
  have c47045 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.1
  have e_762_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_0
  simp only [← c47043, ← c47044, ← c47045] at e_762_0
  have hr := e_762_0
  linear_combination hr

theorem publicBatchWrapper86_f14884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 7) = a (.wire 77 51) * a (.virt 15255) := by
  have c47046 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.1
  have c47047 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.1
  have c47048 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.1
  have e_762_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_1
  simp only [← c47046, ← c47047, ← c47048] at e_762_1
  have hr := e_762_1
  linear_combination hr

theorem publicBatchWrapper86_f14885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 11) = a (.wire 77 51) * a (.virt 15256) := by
  have c47049 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.1
  have c47050 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47051 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_2
  simp only [← c47049, ← c47050, ← c47051] at e_762_2
  have hr := e_762_2
  linear_combination hr

theorem publicBatchWrapper86_f14886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 15) = a (.wire 77 51) * a (.virt 15257) := by
  have c47052 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47053 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47054 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_3
  simp only [← c47052, ← c47053, ← c47054] at e_762_3
  have hr := e_762_3
  linear_combination hr

theorem publicBatchWrapper86_f14887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 19) = a (.wire 77 51) * a (.virt 15258) := by
  have c47055 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47056 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47057 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_4
  simp only [← c47055, ← c47056, ← c47057] at e_762_4
  have hr := e_762_4
  linear_combination hr

theorem publicBatchWrapper86_f14888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 23) = a (.wire 77 51) * a (.virt 15259) := by
  have c47058 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47059 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47060 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_5
  simp only [← c47058, ← c47059, ← c47060] at e_762_5
  have hr := e_762_5
  linear_combination hr

theorem publicBatchWrapper86_f14889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 27) = a (.wire 77 51) * a (.virt 15260) := by
  have c47061 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47062 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47063 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_6
  simp only [← c47061, ← c47062, ← c47063] at e_762_6
  have hr := e_762_6
  linear_combination hr

theorem publicBatchWrapper86_f14890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 31) = a (.wire 77 51) * a (.virt 15261) := by
  have c47064 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47065 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47066 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_7
  simp only [← c47064, ← c47065, ← c47066] at e_762_7
  have hr := e_762_7
  linear_combination hr

theorem publicBatchWrapper86_f14891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 35) = a (.wire 77 51) * a (.virt 15262) := by
  have c47067 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47068 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47069 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_8
  simp only [← c47067, ← c47068, ← c47069] at e_762_8
  have hr := e_762_8
  linear_combination hr

theorem publicBatchWrapper86_f14892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 39) = a (.wire 77 51) * a (.virt 15263) := by
  have c47070 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47071 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47072 := (publicBatchWrapper86_copies1471 a h).1
  have e_762_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_9
  simp only [← c47070, ← c47071, ← c47072] at e_762_9
  have hr := e_762_9
  linear_combination hr

theorem publicBatchWrapper86_f14893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 43) = a (.wire 77 51) * a (.virt 15264) := by
  have c47073 := (publicBatchWrapper86_copies1471 a h).2.1
  have c47074 := (publicBatchWrapper86_copies1471 a h).2.2.1
  have c47075 := (publicBatchWrapper86_copies1471 a h).2.2.2.1
  have e_762_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_10
  simp only [← c47073, ← c47074, ← c47075] at e_762_10
  have hr := e_762_10
  linear_combination hr

theorem publicBatchWrapper86_f14894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 47) = a (.wire 77 51) * a (.virt 15265) := by
  have c47076 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.1
  have c47077 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.1
  have c47078 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.1
  have e_762_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_11
  simp only [← c47076, ← c47077, ← c47078] at e_762_11
  have hr := e_762_11
  linear_combination hr

theorem publicBatchWrapper86_f14895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 51) = a (.wire 77 51) * a (.virt 15266) := by
  have c47079 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.1
  have c47080 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.1
  have c47081 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.1
  have e_762_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_12
  simp only [← c47079, ← c47080, ← c47081] at e_762_12
  have hr := e_762_12
  linear_combination hr

theorem publicBatchWrapper86_f14896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 55) = a (.wire 77 51) * a (.virt 15267) := by
  have c47082 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47083 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47084 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_13
  simp only [← c47082, ← c47083, ← c47084] at e_762_13
  have hr := e_762_13
  linear_combination hr

theorem publicBatchWrapper86_f14897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 59) = a (.wire 77 51) * a (.virt 15268) := by
  have c47085 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47086 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47087 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_14
  simp only [← c47085, ← c47086, ← c47087] at e_762_14
  have hr := e_762_14
  linear_combination hr

theorem publicBatchWrapper86_f14898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 63) = a (.wire 77 51) * a (.virt 15269) := by
  have c47088 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47089 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47090 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_15
  simp only [← c47088, ← c47089, ← c47090] at e_762_15
  have hr := e_762_15
  linear_combination hr

theorem publicBatchWrapper86_f14899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 67) = a (.wire 77 51) * a (.virt 15270) := by
  have c47091 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47092 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47093 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_16
  simp only [← c47091, ← c47092, ← c47093] at e_762_16
  have hr := e_762_16
  linear_combination hr

theorem publicBatchWrapper86_f14900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 71) = a (.wire 77 51) * a (.virt 15271) := by
  have c47094 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47095 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47096 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_17
  simp only [← c47094, ← c47095, ← c47096] at e_762_17
  have hr := e_762_17
  linear_combination hr

theorem publicBatchWrapper86_f14901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 75) = a (.wire 77 51) * a (.virt 15272) := by
  have c47097 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47098 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47099 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_18
  simp only [← c47097, ← c47098, ← c47099] at e_762_18
  have hr := e_762_18
  linear_combination hr

theorem publicBatchWrapper86_f14902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 79) = a (.wire 77 51) * a (.virt 15273) := by
  have c47100 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47101 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47102 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_19
  simp only [← c47100, ← c47101, ← c47102] at e_762_19
  have hr := e_762_19
  linear_combination hr

theorem publicBatchWrapper86_f14903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 3) = a (.wire 77 51) * a (.virt 15274) := by
  have c47103 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47104 := (publicBatchWrapper86_copies1472 a h).1
  have c47105 := (publicBatchWrapper86_copies1472 a h).2.1
  have e_763_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_0
  simp only [← c47103, ← c47104, ← c47105] at e_763_0
  have hr := e_763_0
  linear_combination hr

theorem publicBatchWrapper86_f14904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 7) = a (.wire 77 51) * a (.virt 15275) := by
  have c47106 := (publicBatchWrapper86_copies1472 a h).2.2.1
  have c47107 := (publicBatchWrapper86_copies1472 a h).2.2.2.1
  have c47108 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.1
  have e_763_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_1
  simp only [← c47106, ← c47107, ← c47108] at e_763_1
  have hr := e_763_1
  linear_combination hr

theorem publicBatchWrapper86_f14905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 11) = a (.wire 77 51) * a (.virt 15276) := by
  have c47109 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.1
  have c47110 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.1
  have c47111 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.1
  have e_763_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_2
  simp only [← c47109, ← c47110, ← c47111] at e_763_2
  have hr := e_763_2
  linear_combination hr

theorem publicBatchWrapper86_f14906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 15) = a (.wire 77 51) * a (.virt 15277) := by
  have c47112 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.1
  have c47113 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.1
  have c47114 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_763_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_3
  simp only [← c47112, ← c47113, ← c47114] at e_763_3
  have hr := e_763_3
  linear_combination hr

theorem publicBatchWrapper86_f14907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 19) = a (.wire 77 51) * a (.virt 15278) := by
  have c47115 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47116 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47117 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_4
  simp only [← c47115, ← c47116, ← c47117] at e_763_4
  have hr := e_763_4
  linear_combination hr

theorem publicBatchWrapper86_f14908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 23) = a (.wire 77 51) * a (.virt 15279) := by
  have c47118 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47119 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47120 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_5
  simp only [← c47118, ← c47119, ← c47120] at e_763_5
  have hr := e_763_5
  linear_combination hr

theorem publicBatchWrapper86_f14909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 27) = a (.wire 77 51) * a (.virt 15280) := by
  have c47121 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47122 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47123 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_6
  simp only [← c47121, ← c47122, ← c47123] at e_763_6
  have hr := e_763_6
  linear_combination hr

theorem publicBatchWrapper86_f14910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 31) = a (.wire 77 51) * a (.virt 15281) := by
  have c47124 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47125 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47126 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_7
  simp only [← c47124, ← c47125, ← c47126] at e_763_7
  have hr := e_763_7
  linear_combination hr

theorem publicBatchWrapper86_f14911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 35) = a (.wire 77 51) * a (.virt 15282) := by
  have c47127 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47128 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47129 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_8
  simp only [← c47127, ← c47128, ← c47129] at e_763_8
  have hr := e_763_8
  linear_combination hr

theorem publicBatchWrapper86_f14912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 39) = a (.wire 77 51) * a (.virt 15283) := by
  have c47130 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47131 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47132 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_9
  simp only [← c47130, ← c47131, ← c47132] at e_763_9
  have hr := e_763_9
  linear_combination hr

theorem publicBatchWrapper86_f14913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 43) = a (.wire 77 51) * a (.virt 15284) := by
  have c47133 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47134 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47135 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_763_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_10
  simp only [← c47133, ← c47134, ← c47135] at e_763_10
  have hr := e_763_10
  linear_combination hr

theorem publicBatchWrapper86_f14914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 47) = a (.wire 77 51) * a (.virt 15285) := by
  have c47136 := (publicBatchWrapper86_copies1473 a h).1
  have c47137 := (publicBatchWrapper86_copies1473 a h).2.1
  have c47138 := (publicBatchWrapper86_copies1473 a h).2.2.1
  have e_763_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_11
  simp only [← c47136, ← c47137, ← c47138] at e_763_11
  have hr := e_763_11
  linear_combination hr

theorem publicBatchWrapper86_f14915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 51) = a (.wire 77 51) * a (.virt 15286) := by
  have c47139 := (publicBatchWrapper86_copies1473 a h).2.2.2.1
  have c47140 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.1
  have c47141 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.1
  have e_763_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_12
  simp only [← c47139, ← c47140, ← c47141] at e_763_12
  have hr := e_763_12
  linear_combination hr

theorem publicBatchWrapper86_f14916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 55) = a (.wire 77 51) * a (.virt 15287) := by
  have c47142 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.1
  have c47143 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.1
  have c47144 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.1
  have e_763_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_13
  simp only [← c47142, ← c47143, ← c47144] at e_763_13
  have hr := e_763_13
  linear_combination hr

theorem publicBatchWrapper86_f14917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 59) = a (.wire 77 51) * a (.virt 15288) := by
  have c47145 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.1
  have c47146 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47147 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_14
  simp only [← c47145, ← c47146, ← c47147] at e_763_14
  have hr := e_763_14
  linear_combination hr

theorem publicBatchWrapper86_f14918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 63) = a (.wire 77 51) * a (.virt 15289) := by
  have c47148 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47149 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47150 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_15
  simp only [← c47148, ← c47149, ← c47150] at e_763_15
  have hr := e_763_15
  linear_combination hr

theorem publicBatchWrapper86_f14919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 67) = a (.wire 77 51) * a (.virt 15290) := by
  have c47151 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47152 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47153 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_16
  simp only [← c47151, ← c47152, ← c47153] at e_763_16
  have hr := e_763_16
  linear_combination hr

theorem publicBatchWrapper86_f14920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 71) = a (.wire 77 51) * a (.virt 15291) := by
  have c47154 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47155 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47156 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_17
  simp only [← c47154, ← c47155, ← c47156] at e_763_17
  have hr := e_763_17
  linear_combination hr

theorem publicBatchWrapper86_f14921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 75) = a (.wire 77 51) * a (.virt 15292) := by
  have c47157 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47158 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47159 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_18
  simp only [← c47157, ← c47158, ← c47159] at e_763_18
  have hr := e_763_18
  linear_combination hr

theorem publicBatchWrapper86_f14922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 79) = a (.wire 77 51) * a (.virt 15293) := by
  have c47160 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47161 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47162 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_19
  simp only [← c47160, ← c47161, ← c47162] at e_763_19
  have hr := e_763_19
  linear_combination hr

theorem publicBatchWrapper86_f14923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 3) = a (.wire 77 51) * a (.virt 15294) := by
  have c47163 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47164 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47165 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_0
  simp only [← c47163, ← c47164, ← c47165] at e_764_0
  have hr := e_764_0
  linear_combination hr

theorem publicBatchWrapper86_f14924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 7) = a (.wire 77 51) * a (.virt 15295) := by
  have c47166 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47167 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47168 := (publicBatchWrapper86_copies1474 a h).1
  have e_764_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_1
  simp only [← c47166, ← c47167, ← c47168] at e_764_1
  have hr := e_764_1
  linear_combination hr

theorem publicBatchWrapper86_f14925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 11) = a (.wire 77 51) * a (.virt 15296) := by
  have c47169 := (publicBatchWrapper86_copies1474 a h).2.1
  have c47170 := (publicBatchWrapper86_copies1474 a h).2.2.1
  have c47171 := (publicBatchWrapper86_copies1474 a h).2.2.2.1
  have e_764_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_2
  simp only [← c47169, ← c47170, ← c47171] at e_764_2
  have hr := e_764_2
  linear_combination hr

theorem publicBatchWrapper86_f14926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 15) = a (.wire 77 51) * a (.virt 15297) := by
  have c47172 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.1
  have c47173 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.1
  have c47174 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.1
  have e_764_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_3
  simp only [← c47172, ← c47173, ← c47174] at e_764_3
  have hr := e_764_3
  linear_combination hr

theorem publicBatchWrapper86_f14927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 19) = a (.wire 77 51) * a (.virt 15298) := by
  have c47175 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.1
  have c47176 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.1
  have c47177 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.1
  have e_764_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_4
  simp only [← c47175, ← c47176, ← c47177] at e_764_4
  have hr := e_764_4
  linear_combination hr

theorem publicBatchWrapper86_f14928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 23) = a (.wire 77 51) * a (.virt 15299) := by
  have c47178 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47179 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47180 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_5
  simp only [← c47178, ← c47179, ← c47180] at e_764_5
  have hr := e_764_5
  linear_combination hr

theorem publicBatchWrapper86_f14929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 27) = a (.wire 77 51) * a (.virt 15300) := by
  have c47181 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47182 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47183 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_6
  simp only [← c47181, ← c47182, ← c47183] at e_764_6
  have hr := e_764_6
  linear_combination hr

theorem publicBatchWrapper86_f14930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 31) = a (.wire 77 51) * a (.virt 15301) := by
  have c47184 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47185 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47186 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_7
  simp only [← c47184, ← c47185, ← c47186] at e_764_7
  have hr := e_764_7
  linear_combination hr

theorem publicBatchWrapper86_f14931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 35) = a (.wire 77 51) * a (.virt 15302) := by
  have c47187 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47188 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47189 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_8
  simp only [← c47187, ← c47188, ← c47189] at e_764_8
  have hr := e_764_8
  linear_combination hr

theorem publicBatchWrapper86_f14932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 39) = a (.wire 77 51) * a (.virt 15303) := by
  have c47190 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47191 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47192 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_9
  simp only [← c47190, ← c47191, ← c47192] at e_764_9
  have hr := e_764_9
  linear_combination hr

theorem publicBatchWrapper86_f14933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 43) = a (.wire 77 51) * a (.virt 15304) := by
  have c47193 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47194 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47195 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_10
  simp only [← c47193, ← c47194, ← c47195] at e_764_10
  have hr := e_764_10
  linear_combination hr

theorem publicBatchWrapper86_f14934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 47) = a (.wire 77 51) * a (.virt 15305) := by
  have c47196 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47197 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47198 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_11
  simp only [← c47196, ← c47197, ← c47198] at e_764_11
  have hr := e_764_11
  linear_combination hr

theorem publicBatchWrapper86_f14935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 51) = a (.wire 77 51) * a (.virt 15306) := by
  have c47199 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47200 := (publicBatchWrapper86_copies1475 a h).1
  have c47201 := (publicBatchWrapper86_copies1475 a h).2.1
  have e_764_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_12
  simp only [← c47199, ← c47200, ← c47201] at e_764_12
  have hr := e_764_12
  linear_combination hr

theorem publicBatchWrapper86_f14936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 55) = a (.wire 77 51) * a (.virt 15307) := by
  have c47202 := (publicBatchWrapper86_copies1475 a h).2.2.1
  have c47203 := (publicBatchWrapper86_copies1475 a h).2.2.2.1
  have c47204 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.1
  have e_764_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_13
  simp only [← c47202, ← c47203, ← c47204] at e_764_13
  have hr := e_764_13
  linear_combination hr

theorem publicBatchWrapper86_f14937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 59) = a (.wire 77 51) * a (.virt 15308) := by
  have c47205 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.1
  have c47206 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.1
  have c47207 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.1
  have e_764_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_14
  simp only [← c47205, ← c47206, ← c47207] at e_764_14
  have hr := e_764_14
  linear_combination hr

theorem publicBatchWrapper86_f14938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 63) = a (.wire 77 51) * a (.virt 15309) := by
  have c47208 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.1
  have c47209 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.1
  have c47210 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_764_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_15
  simp only [← c47208, ← c47209, ← c47210] at e_764_15
  have hr := e_764_15
  linear_combination hr

theorem publicBatchWrapper86_f14939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 67) = a (.wire 77 51) * a (.virt 15310) := by
  have c47211 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47212 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47213 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_16
  simp only [← c47211, ← c47212, ← c47213] at e_764_16
  have hr := e_764_16
  linear_combination hr

theorem publicBatchWrapper86_f14940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 71) = a (.wire 77 51) * a (.virt 15311) := by
  have c47214 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47215 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47216 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_17
  simp only [← c47214, ← c47215, ← c47216] at e_764_17
  have hr := e_764_17
  linear_combination hr

theorem publicBatchWrapper86_f14941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 75) = a (.wire 77 51) * a (.virt 15312) := by
  have c47217 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47218 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47219 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_18
  simp only [← c47217, ← c47218, ← c47219] at e_764_18
  have hr := e_764_18
  linear_combination hr

theorem publicBatchWrapper86_f14942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 79) = a (.wire 77 51) * a (.virt 15313) := by
  have c47220 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47221 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47222 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_19
  simp only [← c47220, ← c47221, ← c47222] at e_764_19
  have hr := e_764_19
  linear_combination hr

theorem publicBatchWrapper86_f14943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 3) = a (.wire 77 51) * a (.virt 15314) := by
  have c47223 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47224 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47225 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_0
  simp only [← c47223, ← c47224, ← c47225] at e_765_0
  have hr := e_765_0
  linear_combination hr

theorem publicBatchWrapper86_f14944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 7) = a (.wire 77 51) * a (.virt 15315) := by
  have c47226 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47227 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47228 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_1
  simp only [← c47226, ← c47227, ← c47228] at e_765_1
  have hr := e_765_1
  linear_combination hr

theorem publicBatchWrapper86_f14945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 11) = a (.wire 77 51) * a (.virt 15316) := by
  have c47229 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47230 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47231 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_765_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_2
  simp only [← c47229, ← c47230, ← c47231] at e_765_2
  have hr := e_765_2
  linear_combination hr

theorem publicBatchWrapper86_f14946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 15) = a (.wire 77 51) * a (.virt 15317) := by
  have c47232 := (publicBatchWrapper86_copies1476 a h).1
  have c47233 := (publicBatchWrapper86_copies1476 a h).2.1
  have c47234 := (publicBatchWrapper86_copies1476 a h).2.2.1
  have e_765_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_3
  simp only [← c47232, ← c47233, ← c47234] at e_765_3
  have hr := e_765_3
  linear_combination hr

theorem publicBatchWrapper86_f14947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 19) = a (.wire 77 51) * a (.virt 15318) := by
  have c47235 := (publicBatchWrapper86_copies1476 a h).2.2.2.1
  have c47236 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.1
  have c47237 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.1
  have e_765_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_4
  simp only [← c47235, ← c47236, ← c47237] at e_765_4
  have hr := e_765_4
  linear_combination hr

theorem publicBatchWrapper86_f14948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 23) = a (.wire 77 51) * a (.virt 15319) := by
  have c47238 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.1
  have c47239 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.1
  have c47240 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.1
  have e_765_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_5
  simp only [← c47238, ← c47239, ← c47240] at e_765_5
  have hr := e_765_5
  linear_combination hr

theorem publicBatchWrapper86_f14949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 27) = a (.wire 77 51) * a (.virt 15320) := by
  have c47241 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.1
  have c47242 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47243 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_6
  simp only [← c47241, ← c47242, ← c47243] at e_765_6
  have hr := e_765_6
  linear_combination hr

theorem publicBatchWrapper86_f14950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 31) = a (.wire 77 51) * a (.virt 15321) := by
  have c47244 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47245 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47246 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_7
  simp only [← c47244, ← c47245, ← c47246] at e_765_7
  have hr := e_765_7
  linear_combination hr

theorem publicBatchWrapper86_f14951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 35) = a (.wire 77 51) * a (.virt 15322) := by
  have c47247 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47248 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47249 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_8
  simp only [← c47247, ← c47248, ← c47249] at e_765_8
  have hr := e_765_8
  linear_combination hr

theorem publicBatchWrapper86_f14952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 39) = a (.wire 77 51) * a (.virt 15323) := by
  have c47250 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47251 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47252 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_9
  simp only [← c47250, ← c47251, ← c47252] at e_765_9
  have hr := e_765_9
  linear_combination hr

theorem publicBatchWrapper86_f14953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 43) = a (.wire 77 51) * a (.virt 15324) := by
  have c47253 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47254 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47255 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_10
  simp only [← c47253, ← c47254, ← c47255] at e_765_10
  have hr := e_765_10
  linear_combination hr

theorem publicBatchWrapper86_f14954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 47) = a (.wire 77 51) * a (.virt 15325) := by
  have c47256 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47257 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47258 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_11
  simp only [← c47256, ← c47257, ← c47258] at e_765_11
  have hr := e_765_11
  linear_combination hr

theorem publicBatchWrapper86_f14955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 51) = a (.wire 77 51) * a (.virt 15326) := by
  have c47259 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47260 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47261 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_12
  simp only [← c47259, ← c47260, ← c47261] at e_765_12
  have hr := e_765_12
  linear_combination hr

theorem publicBatchWrapper86_f14956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 55) = a (.wire 77 51) * a (.virt 15327) := by
  have c47262 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47263 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47264 := (publicBatchWrapper86_copies1477 a h).1
  have e_765_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_13
  simp only [← c47262, ← c47263, ← c47264] at e_765_13
  have hr := e_765_13
  linear_combination hr

theorem publicBatchWrapper86_f14957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 59) = a (.wire 77 51) * a (.virt 15328) := by
  have c47265 := (publicBatchWrapper86_copies1477 a h).2.1
  have c47266 := (publicBatchWrapper86_copies1477 a h).2.2.1
  have c47267 := (publicBatchWrapper86_copies1477 a h).2.2.2.1
  have e_765_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_14
  simp only [← c47265, ← c47266, ← c47267] at e_765_14
  have hr := e_765_14
  linear_combination hr

theorem publicBatchWrapper86_f14958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 63) = a (.wire 77 51) * a (.virt 15329) := by
  have c47268 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.1
  have c47269 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.1
  have c47270 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.1
  have e_765_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_15
  simp only [← c47268, ← c47269, ← c47270] at e_765_15
  have hr := e_765_15
  linear_combination hr

theorem publicBatchWrapper86_f14959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 67) = a (.wire 77 51) * a (.virt 15330) := by
  have c47271 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.1
  have c47272 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.1
  have c47273 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.1
  have e_765_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_16
  simp only [← c47271, ← c47272, ← c47273] at e_765_16
  have hr := e_765_16
  linear_combination hr

theorem publicBatchWrapper86_f14960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 71) = a (.wire 77 51) * a (.virt 15331) := by
  have c47274 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47275 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47276 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_17
  simp only [← c47274, ← c47275, ← c47276] at e_765_17
  have hr := e_765_17
  linear_combination hr

theorem publicBatchWrapper86_f14961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 75) = a (.wire 77 51) * a (.virt 15332) := by
  have c47277 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47278 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47279 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_18
  simp only [← c47277, ← c47278, ← c47279] at e_765_18
  have hr := e_765_18
  linear_combination hr

theorem publicBatchWrapper86_f14962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 79) = a (.wire 77 51) * a (.virt 15333) := by
  have c47280 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47281 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47282 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_19
  simp only [← c47280, ← c47281, ← c47282] at e_765_19
  have hr := e_765_19
  linear_combination hr

theorem publicBatchWrapper86_f14963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 3) = a (.wire 77 51) * a (.virt 15334) := by
  have c47283 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47284 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47285 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_0
  simp only [← c47283, ← c47284, ← c47285] at e_766_0
  have hr := e_766_0
  linear_combination hr

theorem publicBatchWrapper86_f14964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 7) = a (.wire 77 51) * a (.virt 15335) := by
  have c47286 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47287 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47288 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_1
  simp only [← c47286, ← c47287, ← c47288] at e_766_1
  have hr := e_766_1
  linear_combination hr

theorem publicBatchWrapper86_f14965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 11) = a (.wire 77 51) * a (.virt 15336) := by
  have c47289 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47290 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47291 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_2
  simp only [← c47289, ← c47290, ← c47291] at e_766_2
  have hr := e_766_2
  linear_combination hr

theorem publicBatchWrapper86_f14966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 15) = a (.wire 77 51) * a (.virt 15337) := by
  have c47292 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47293 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47294 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_3
  simp only [← c47292, ← c47293, ← c47294] at e_766_3
  have hr := e_766_3
  linear_combination hr

theorem publicBatchWrapper86_f14967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 19) = a (.wire 77 51) * a (.virt 15338) := by
  have c47295 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47296 := (publicBatchWrapper86_copies1478 a h).1
  have c47297 := (publicBatchWrapper86_copies1478 a h).2.1
  have e_766_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_4
  simp only [← c47295, ← c47296, ← c47297] at e_766_4
  have hr := e_766_4
  linear_combination hr

theorem publicBatchWrapper86_f14968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 23) = a (.wire 77 51) * a (.virt 15339) := by
  have c47298 := (publicBatchWrapper86_copies1478 a h).2.2.1
  have c47299 := (publicBatchWrapper86_copies1478 a h).2.2.2.1
  have c47300 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.1
  have e_766_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_5
  simp only [← c47298, ← c47299, ← c47300] at e_766_5
  have hr := e_766_5
  linear_combination hr

theorem publicBatchWrapper86_f14969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 27) = a (.wire 77 51) * a (.virt 15340) := by
  have c47301 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.1
  have c47302 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.1
  have c47303 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.1
  have e_766_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_6
  simp only [← c47301, ← c47302, ← c47303] at e_766_6
  have hr := e_766_6
  linear_combination hr

theorem publicBatchWrapper86_f14970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 31) = a (.wire 77 51) * a (.virt 15341) := by
  have c47304 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.1
  have c47305 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.1
  have c47306 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_766_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_7
  simp only [← c47304, ← c47305, ← c47306] at e_766_7
  have hr := e_766_7
  linear_combination hr

theorem publicBatchWrapper86_f14971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 35) = a (.wire 77 51) * a (.virt 15342) := by
  have c47307 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47308 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47309 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_8
  simp only [← c47307, ← c47308, ← c47309] at e_766_8
  have hr := e_766_8
  linear_combination hr

theorem publicBatchWrapper86_f14972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 39) = a (.wire 77 51) * a (.virt 15343) := by
  have c47310 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47311 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47312 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_9
  simp only [← c47310, ← c47311, ← c47312] at e_766_9
  have hr := e_766_9
  linear_combination hr

theorem publicBatchWrapper86_f14973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 43) = a (.wire 77 51) * a (.virt 15344) := by
  have c47313 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47314 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47315 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_10
  simp only [← c47313, ← c47314, ← c47315] at e_766_10
  have hr := e_766_10
  linear_combination hr

theorem publicBatchWrapper86_f14974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 47) = a (.wire 77 51) * a (.virt 15345) := by
  have c47316 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47317 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47318 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_11
  simp only [← c47316, ← c47317, ← c47318] at e_766_11
  have hr := e_766_11
  linear_combination hr

theorem publicBatchWrapper86_f14975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 51) = a (.wire 77 51) * a (.virt 15346) := by
  have c47319 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47320 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47321 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_12
  simp only [← c47319, ← c47320, ← c47321] at e_766_12
  have hr := e_766_12
  linear_combination hr

theorem publicBatchWrapper86_f14976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 55) = a (.wire 77 51) * a (.virt 15347) := by
  have c47322 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47323 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47324 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_13
  simp only [← c47322, ← c47323, ← c47324] at e_766_13
  have hr := e_766_13
  linear_combination hr

theorem publicBatchWrapper86_f14977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 59) = a (.wire 77 51) * a (.virt 15348) := by
  have c47325 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47326 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47327 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_766_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_14
  simp only [← c47325, ← c47326, ← c47327] at e_766_14
  have hr := e_766_14
  linear_combination hr

theorem publicBatchWrapper86_f14978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 63) = a (.wire 77 51) * a (.virt 15349) := by
  have c47328 := (publicBatchWrapper86_copies1479 a h).1
  have c47329 := (publicBatchWrapper86_copies1479 a h).2.1
  have c47330 := (publicBatchWrapper86_copies1479 a h).2.2.1
  have e_766_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_15
  simp only [← c47328, ← c47329, ← c47330] at e_766_15
  have hr := e_766_15
  linear_combination hr

theorem publicBatchWrapper86_f14979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 67) = a (.wire 77 51) * a (.virt 15350) := by
  have c47331 := (publicBatchWrapper86_copies1479 a h).2.2.2.1
  have c47332 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.1
  have c47333 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.1
  have e_766_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_16
  simp only [← c47331, ← c47332, ← c47333] at e_766_16
  have hr := e_766_16
  linear_combination hr

theorem publicBatchWrapper86_f14980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 71) = a (.wire 77 51) * a (.virt 15351) := by
  have c47334 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.1
  have c47335 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.1
  have c47336 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.1
  have e_766_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_17
  simp only [← c47334, ← c47335, ← c47336] at e_766_17
  have hr := e_766_17
  linear_combination hr

theorem publicBatchWrapper86_f14981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 75) = a (.wire 77 51) * a (.virt 15352) := by
  have c47337 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.1
  have c47338 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47339 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_18
  simp only [← c47337, ← c47338, ← c47339] at e_766_18
  have hr := e_766_18
  linear_combination hr

theorem publicBatchWrapper86_f14982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 79) = a (.wire 77 51) * a (.virt 15353) := by
  have c47340 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47341 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47342 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_19
  simp only [← c47340, ← c47341, ← c47342] at e_766_19
  have hr := e_766_19
  linear_combination hr

theorem publicBatchWrapper86_f14983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 3) = a (.wire 77 51) * a (.virt 15354) := by
  have c47343 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47344 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47345 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_0
  simp only [← c47343, ← c47344, ← c47345] at e_767_0
  have hr := e_767_0
  linear_combination hr

theorem publicBatchWrapper86_f14984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 7) = a (.wire 77 51) * a (.virt 15355) := by
  have c47346 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47347 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47348 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_1
  simp only [← c47346, ← c47347, ← c47348] at e_767_1
  have hr := e_767_1
  linear_combination hr

theorem publicBatchWrapper86_f14985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 11) = a (.wire 77 51) * a (.virt 15356) := by
  have c47349 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47350 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47351 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_2
  simp only [← c47349, ← c47350, ← c47351] at e_767_2
  have hr := e_767_2
  linear_combination hr

theorem publicBatchWrapper86_f14986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 15) = a (.wire 77 51) * a (.virt 15357) := by
  have c47352 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47353 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47354 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_3
  simp only [← c47352, ← c47353, ← c47354] at e_767_3
  have hr := e_767_3
  linear_combination hr

theorem publicBatchWrapper86_f14987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 19) = a (.wire 77 51) * a (.virt 15358) := by
  have c47355 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47356 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47357 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_4
  simp only [← c47355, ← c47356, ← c47357] at e_767_4
  have hr := e_767_4
  linear_combination hr

theorem publicBatchWrapper86_f14988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 23) = a (.wire 77 51) * a (.virt 15359) := by
  have c47358 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47359 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47360 := (publicBatchWrapper86_copies1480 a h).1
  have e_767_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_5
  simp only [← c47358, ← c47359, ← c47360] at e_767_5
  have hr := e_767_5
  linear_combination hr

theorem publicBatchWrapper86_f14989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 27) = a (.wire 77 51) * a (.virt 15360) := by
  have c47361 := (publicBatchWrapper86_copies1480 a h).2.1
  have c47362 := (publicBatchWrapper86_copies1480 a h).2.2.1
  have c47363 := (publicBatchWrapper86_copies1480 a h).2.2.2.1
  have e_767_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_6
  simp only [← c47361, ← c47362, ← c47363] at e_767_6
  have hr := e_767_6
  linear_combination hr

theorem publicBatchWrapper86_f14990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 31) = a (.wire 77 51) * a (.virt 15361) := by
  have c47364 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.1
  have c47365 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.1
  have c47366 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.1
  have e_767_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_7
  simp only [← c47364, ← c47365, ← c47366] at e_767_7
  have hr := e_767_7
  linear_combination hr

theorem publicBatchWrapper86_f14991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 35) = a (.wire 77 51) * a (.virt 15362) := by
  have c47367 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.1
  have c47368 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.1
  have c47369 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.1
  have e_767_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_8
  simp only [← c47367, ← c47368, ← c47369] at e_767_8
  have hr := e_767_8
  linear_combination hr

theorem publicBatchWrapper86_f14992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 39) = a (.wire 77 51) * a (.virt 15363) := by
  have c47370 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47371 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47372 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_9
  simp only [← c47370, ← c47371, ← c47372] at e_767_9
  have hr := e_767_9
  linear_combination hr

theorem publicBatchWrapper86_f14993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 43) = a (.wire 77 51) * a (.virt 15364) := by
  have c47373 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47374 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47375 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_10
  simp only [← c47373, ← c47374, ← c47375] at e_767_10
  have hr := e_767_10
  linear_combination hr

theorem publicBatchWrapper86_f14994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 47) = a (.wire 77 51) * a (.virt 15365) := by
  have c47376 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47377 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47378 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_11
  simp only [← c47376, ← c47377, ← c47378] at e_767_11
  have hr := e_767_11
  linear_combination hr

theorem publicBatchWrapper86_f14995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 51) = a (.wire 77 51) * a (.virt 15366) := by
  have c47379 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47380 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47381 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_12
  simp only [← c47379, ← c47380, ← c47381] at e_767_12
  have hr := e_767_12
  linear_combination hr

theorem publicBatchWrapper86_f14996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 55) = a (.wire 77 51) * a (.virt 15367) := by
  have c47382 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47383 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47384 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_13
  simp only [← c47382, ← c47383, ← c47384] at e_767_13
  have hr := e_767_13
  linear_combination hr

theorem publicBatchWrapper86_f14997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 59) = a (.wire 77 51) * a (.virt 15368) := by
  have c47385 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47386 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47387 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_14
  simp only [← c47385, ← c47386, ← c47387] at e_767_14
  have hr := e_767_14
  linear_combination hr

theorem publicBatchWrapper86_f14998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 63) = a (.wire 77 51) * a (.virt 15369) := by
  have c47388 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47389 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47390 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_15
  simp only [← c47388, ← c47389, ← c47390] at e_767_15
  have hr := e_767_15
  linear_combination hr

theorem publicBatchWrapper86_f14999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 67) = a (.wire 79 7) * a (.virt 15410) := by
  have c47391 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47392 := (publicBatchWrapper86_copies1481 a h).1
  have c47393 := (publicBatchWrapper86_copies1481 a h).2.1
  have e_767_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_16
  simp only [← c47391, ← c47392, ← c47393] at e_767_16
  have hr := e_767_16
  linear_combination hr

theorem publicBatchWrapper86_f15000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 71) = a (.wire 79 7) * a (.virt 15411) := by
  have c47394 := (publicBatchWrapper86_copies1481 a h).2.2.1
  have c47395 := (publicBatchWrapper86_copies1481 a h).2.2.2.1
  have c47396 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.1
  have e_767_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_17
  simp only [← c47394, ← c47395, ← c47396] at e_767_17
  have hr := e_767_17
  linear_combination hr

theorem publicBatchWrapper86_f15001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 75) = a (.wire 79 7) * a (.virt 15412) := by
  have c47397 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.1
  have c47398 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.1
  have c47399 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.1
  have e_767_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_18
  simp only [← c47397, ← c47398, ← c47399] at e_767_18
  have hr := e_767_18
  linear_combination hr

theorem publicBatchWrapper86_f15002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 79) = a (.wire 79 7) * a (.virt 15413) := by
  have c47400 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.1
  have c47401 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.1
  have c47402 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_767_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_19
  simp only [← c47400, ← c47401, ← c47402] at e_767_19
  have hr := e_767_19
  linear_combination hr

theorem publicBatchWrapper86_f15003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 3) = a (.wire 79 7) * a (.virt 15414) := by
  have c47403 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47404 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47405 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_0
  simp only [← c47403, ← c47404, ← c47405] at e_768_0
  have hr := e_768_0
  linear_combination hr

theorem publicBatchWrapper86_f15004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 7) = a (.wire 79 7) * a (.virt 15415) := by
  have c47406 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47407 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47408 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_1
  simp only [← c47406, ← c47407, ← c47408] at e_768_1
  have hr := e_768_1
  linear_combination hr

theorem publicBatchWrapper86_f15005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 11) = a (.wire 79 7) * a (.virt 15416) := by
  have c47409 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47410 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47411 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_2
  simp only [← c47409, ← c47410, ← c47411] at e_768_2
  have hr := e_768_2
  linear_combination hr

theorem publicBatchWrapper86_f15006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 15) = a (.wire 79 7) * a (.virt 15417) := by
  have c47412 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47413 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47414 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_3
  simp only [← c47412, ← c47413, ← c47414] at e_768_3
  have hr := e_768_3
  linear_combination hr

theorem publicBatchWrapper86_f15007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 19) = a (.wire 79 7) * a (.virt 15418) := by
  have c47415 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47416 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47417 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_4
  simp only [← c47415, ← c47416, ← c47417] at e_768_4
  have hr := e_768_4
  linear_combination hr

theorem publicBatchWrapper86_f15008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 23) = a (.wire 79 7) * a (.virt 15419) := by
  have c47418 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47419 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47420 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_5
  simp only [← c47418, ← c47419, ← c47420] at e_768_5
  have hr := e_768_5
  linear_combination hr

theorem publicBatchWrapper86_f15009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 27) = a (.wire 79 7) * a (.virt 15420) := by
  have c47421 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47422 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47423 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_768_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_6
  simp only [← c47421, ← c47422, ← c47423] at e_768_6
  have hr := e_768_6
  linear_combination hr

theorem publicBatchWrapper86_f15010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 31) = a (.wire 79 7) * a (.virt 15421) := by
  have c47424 := (publicBatchWrapper86_copies1482 a h).1
  have c47425 := (publicBatchWrapper86_copies1482 a h).2.1
  have c47426 := (publicBatchWrapper86_copies1482 a h).2.2.1
  have e_768_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_7
  simp only [← c47424, ← c47425, ← c47426] at e_768_7
  have hr := e_768_7
  linear_combination hr

theorem publicBatchWrapper86_f15011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 35) = a (.wire 79 7) * a (.virt 15422) := by
  have c47427 := (publicBatchWrapper86_copies1482 a h).2.2.2.1
  have c47428 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.1
  have c47429 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.1
  have e_768_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_8
  simp only [← c47427, ← c47428, ← c47429] at e_768_8
  have hr := e_768_8
  linear_combination hr

theorem publicBatchWrapper86_f15012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 39) = a (.wire 79 7) * a (.virt 15423) := by
  have c47430 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.1
  have c47431 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.1
  have c47432 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.1
  have e_768_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_9
  simp only [← c47430, ← c47431, ← c47432] at e_768_9
  have hr := e_768_9
  linear_combination hr

theorem publicBatchWrapper86_f15013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 43) = a (.wire 79 7) * a (.virt 15424) := by
  have c47433 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.1
  have c47434 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47435 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_10
  simp only [← c47433, ← c47434, ← c47435] at e_768_10
  have hr := e_768_10
  linear_combination hr

theorem publicBatchWrapper86_f15014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 47) = a (.wire 79 7) * a (.virt 15425) := by
  have c47436 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47437 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47438 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_11
  simp only [← c47436, ← c47437, ← c47438] at e_768_11
  have hr := e_768_11
  linear_combination hr

theorem publicBatchWrapper86_f15015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 51) = a (.wire 79 7) * a (.virt 15426) := by
  have c47439 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47440 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47441 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_12
  simp only [← c47439, ← c47440, ← c47441] at e_768_12
  have hr := e_768_12
  linear_combination hr

theorem publicBatchWrapper86_f15016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 55) = a (.wire 79 7) * a (.virt 15427) := by
  have c47442 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47443 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47444 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_13
  simp only [← c47442, ← c47443, ← c47444] at e_768_13
  have hr := e_768_13
  linear_combination hr

theorem publicBatchWrapper86_f15017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 59) = a (.wire 79 7) * a (.virt 15428) := by
  have c47445 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47446 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47447 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_14
  simp only [← c47445, ← c47446, ← c47447] at e_768_14
  have hr := e_768_14
  linear_combination hr

theorem publicBatchWrapper86_f15018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 63) = a (.wire 79 7) * a (.virt 15429) := by
  have c47448 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47449 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47450 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_15
  simp only [← c47448, ← c47449, ← c47450] at e_768_15
  have hr := e_768_15
  linear_combination hr

theorem publicBatchWrapper86_f15019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 67) = a (.wire 79 7) * a (.virt 15430) := by
  have c47451 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47452 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47453 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_16
  simp only [← c47451, ← c47452, ← c47453] at e_768_16
  have hr := e_768_16
  linear_combination hr

theorem publicBatchWrapper86_f15020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 71) = a (.wire 79 7) * a (.virt 15431) := by
  have c47454 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47455 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47456 := (publicBatchWrapper86_copies1483 a h).1
  have e_768_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_17
  simp only [← c47454, ← c47455, ← c47456] at e_768_17
  have hr := e_768_17
  linear_combination hr

theorem publicBatchWrapper86_f15021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 75) = a (.wire 79 7) * a (.virt 15432) := by
  have c47457 := (publicBatchWrapper86_copies1483 a h).2.1
  have c47458 := (publicBatchWrapper86_copies1483 a h).2.2.1
  have c47459 := (publicBatchWrapper86_copies1483 a h).2.2.2.1
  have e_768_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_18
  simp only [← c47457, ← c47458, ← c47459] at e_768_18
  have hr := e_768_18
  linear_combination hr

theorem publicBatchWrapper86_f15022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 79) = a (.wire 79 7) * a (.virt 15433) := by
  have c47460 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.1
  have c47461 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.1
  have c47462 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.1
  have e_768_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_19
  simp only [← c47460, ← c47461, ← c47462] at e_768_19
  have hr := e_768_19
  linear_combination hr

theorem publicBatchWrapper86_f15023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 3) = a (.wire 79 7) * a (.virt 15434) := by
  have c47463 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.1
  have c47464 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.1
  have c47465 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.1
  have e_769_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_0
  simp only [← c47463, ← c47464, ← c47465] at e_769_0
  have hr := e_769_0
  linear_combination hr

theorem publicBatchWrapper86_f15024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 7) = a (.wire 79 7) * a (.virt 15435) := by
  have c47466 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47467 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47468 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_1
  simp only [← c47466, ← c47467, ← c47468] at e_769_1
  have hr := e_769_1
  linear_combination hr

theorem publicBatchWrapper86_f15025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 11) = a (.wire 79 7) * a (.virt 15436) := by
  have c47469 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47470 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47471 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_2
  simp only [← c47469, ← c47470, ← c47471] at e_769_2
  have hr := e_769_2
  linear_combination hr

theorem publicBatchWrapper86_f15026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 15) = a (.wire 79 7) * a (.virt 15437) := by
  have c47472 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47473 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47474 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_3
  simp only [← c47472, ← c47473, ← c47474] at e_769_3
  have hr := e_769_3
  linear_combination hr

theorem publicBatchWrapper86_f15027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 19) = a (.wire 79 7) * a (.virt 15438) := by
  have c47475 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47476 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47477 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_4
  simp only [← c47475, ← c47476, ← c47477] at e_769_4
  have hr := e_769_4
  linear_combination hr

theorem publicBatchWrapper86_f15028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 23) = a (.wire 79 7) * a (.virt 15439) := by
  have c47478 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47479 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47480 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_5
  simp only [← c47478, ← c47479, ← c47480] at e_769_5
  have hr := e_769_5
  linear_combination hr

theorem publicBatchWrapper86_f15029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 27) = a (.wire 79 7) * a (.virt 15440) := by
  have c47481 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47482 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47483 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_6
  simp only [← c47481, ← c47482, ← c47483] at e_769_6
  have hr := e_769_6
  linear_combination hr

theorem publicBatchWrapper86_f15030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 31) = a (.wire 79 7) * a (.virt 15441) := by
  have c47484 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47485 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47486 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_7
  simp only [← c47484, ← c47485, ← c47486] at e_769_7
  have hr := e_769_7
  linear_combination hr

theorem publicBatchWrapper86_f15031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 35) = a (.wire 79 7) * a (.virt 15442) := by
  have c47487 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47488 := (publicBatchWrapper86_copies1484 a h).1
  have c47489 := (publicBatchWrapper86_copies1484 a h).2.1
  have e_769_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_8
  simp only [← c47487, ← c47488, ← c47489] at e_769_8
  have hr := e_769_8
  linear_combination hr

theorem publicBatchWrapper86_f15032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 39) = a (.wire 79 7) * a (.virt 15443) := by
  have c47490 := (publicBatchWrapper86_copies1484 a h).2.2.1
  have c47491 := (publicBatchWrapper86_copies1484 a h).2.2.2.1
  have c47492 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.1
  have e_769_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_9
  simp only [← c47490, ← c47491, ← c47492] at e_769_9
  have hr := e_769_9
  linear_combination hr

theorem publicBatchWrapper86_f15033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 43) = a (.wire 79 7) * a (.virt 15444) := by
  have c47493 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.1
  have c47494 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.1
  have c47495 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.1
  have e_769_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_10
  simp only [← c47493, ← c47494, ← c47495] at e_769_10
  have hr := e_769_10
  linear_combination hr

theorem publicBatchWrapper86_f15034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 47) = a (.wire 79 7) * a (.virt 15445) := by
  have c47496 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.1
  have c47497 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.1
  have c47498 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_769_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_11
  simp only [← c47496, ← c47497, ← c47498] at e_769_11
  have hr := e_769_11
  linear_combination hr

theorem publicBatchWrapper86_f15035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 51) = a (.wire 79 7) * a (.virt 15446) := by
  have c47499 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47500 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47501 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_12
  simp only [← c47499, ← c47500, ← c47501] at e_769_12
  have hr := e_769_12
  linear_combination hr

theorem publicBatchWrapper86_f15036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 55) = a (.wire 79 7) * a (.virt 15447) := by
  have c47502 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47503 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47504 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_13
  simp only [← c47502, ← c47503, ← c47504] at e_769_13
  have hr := e_769_13
  linear_combination hr

theorem publicBatchWrapper86_f15037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 59) = a (.wire 79 7) * a (.virt 15448) := by
  have c47505 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47506 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47507 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_14
  simp only [← c47505, ← c47506, ← c47507] at e_769_14
  have hr := e_769_14
  linear_combination hr

theorem publicBatchWrapper86_f15038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 63) = a (.wire 79 7) * a (.virt 15449) := by
  have c47508 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47509 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47510 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_15
  simp only [← c47508, ← c47509, ← c47510] at e_769_15
  have hr := e_769_15
  linear_combination hr

theorem publicBatchWrapper86_f15039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 67) = a (.wire 79 7) * a (.virt 15450) := by
  have c47511 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47512 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47513 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_16
  simp only [← c47511, ← c47512, ← c47513] at e_769_16
  have hr := e_769_16
  linear_combination hr

theorem publicBatchWrapper86_f15040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 71) = a (.wire 79 7) * a (.virt 15451) := by
  have c47514 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47515 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47516 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_17
  simp only [← c47514, ← c47515, ← c47516] at e_769_17
  have hr := e_769_17
  linear_combination hr

theorem publicBatchWrapper86_f15041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 75) = a (.wire 79 7) * a (.virt 15452) := by
  have c47517 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47518 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47519 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_769_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_18
  simp only [← c47517, ← c47518, ← c47519] at e_769_18
  have hr := e_769_18
  linear_combination hr

theorem publicBatchWrapper86_f15042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 79) = a (.wire 79 7) * a (.virt 15453) := by
  have c47520 := (publicBatchWrapper86_copies1485 a h).1
  have c47521 := (publicBatchWrapper86_copies1485 a h).2.1
  have c47522 := (publicBatchWrapper86_copies1485 a h).2.2.1
  have e_769_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_19
  simp only [← c47520, ← c47521, ← c47522] at e_769_19
  have hr := e_769_19
  linear_combination hr

theorem publicBatchWrapper86_f15043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 3) = a (.wire 79 7) * a (.virt 15454) := by
  have c47523 := (publicBatchWrapper86_copies1485 a h).2.2.2.1
  have c47524 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.1
  have c47525 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.1
  have e_770_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_0
  simp only [← c47523, ← c47524, ← c47525] at e_770_0
  have hr := e_770_0
  linear_combination hr

theorem publicBatchWrapper86_f15044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 7) = a (.wire 79 7) * a (.virt 15455) := by
  have c47526 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.1
  have c47527 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.1
  have c47528 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.1
  have e_770_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_1
  simp only [← c47526, ← c47527, ← c47528] at e_770_1
  have hr := e_770_1
  linear_combination hr

theorem publicBatchWrapper86_f15045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 11) = a (.wire 79 7) * a (.virt 15456) := by
  have c47529 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.1
  have c47530 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47531 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_2
  simp only [← c47529, ← c47530, ← c47531] at e_770_2
  have hr := e_770_2
  linear_combination hr

theorem publicBatchWrapper86_f15046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 15) = a (.wire 79 7) * a (.virt 15457) := by
  have c47532 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47533 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47534 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_3
  simp only [← c47532, ← c47533, ← c47534] at e_770_3
  have hr := e_770_3
  linear_combination hr

theorem publicBatchWrapper86_f15047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 19) = a (.wire 79 7) * a (.virt 15458) := by
  have c47535 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47536 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47537 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_4
  simp only [← c47535, ← c47536, ← c47537] at e_770_4
  have hr := e_770_4
  linear_combination hr

theorem publicBatchWrapper86_f15048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 23) = a (.wire 79 7) * a (.virt 15459) := by
  have c47538 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47539 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47540 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_5
  simp only [← c47538, ← c47539, ← c47540] at e_770_5
  have hr := e_770_5
  linear_combination hr

theorem publicBatchWrapper86_f15049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 27) = a (.wire 79 7) * a (.virt 15460) := by
  have c47541 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47542 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47543 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_6
  simp only [← c47541, ← c47542, ← c47543] at e_770_6
  have hr := e_770_6
  linear_combination hr

theorem publicBatchWrapper86_f15050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 31) = a (.wire 79 7) * a (.virt 15461) := by
  have c47544 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47545 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47546 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_7
  simp only [← c47544, ← c47545, ← c47546] at e_770_7
  have hr := e_770_7
  linear_combination hr

theorem publicBatchWrapper86_f15051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 35) = a (.wire 79 7) * a (.virt 15462) := by
  have c47547 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47548 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47549 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_8
  simp only [← c47547, ← c47548, ← c47549] at e_770_8
  have hr := e_770_8
  linear_combination hr

theorem publicBatchWrapper86_f15052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 39) = a (.wire 79 7) * a (.virt 15463) := by
  have c47550 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47551 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47552 := (publicBatchWrapper86_copies1486 a h).1
  have e_770_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_9
  simp only [← c47550, ← c47551, ← c47552] at e_770_9
  have hr := e_770_9
  linear_combination hr

theorem publicBatchWrapper86_f15053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 43) = a (.wire 79 7) * a (.virt 15464) := by
  have c47553 := (publicBatchWrapper86_copies1486 a h).2.1
  have c47554 := (publicBatchWrapper86_copies1486 a h).2.2.1
  have c47555 := (publicBatchWrapper86_copies1486 a h).2.2.2.1
  have e_770_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_10
  simp only [← c47553, ← c47554, ← c47555] at e_770_10
  have hr := e_770_10
  linear_combination hr

theorem publicBatchWrapper86_f15054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 47) = a (.wire 79 7) * a (.virt 15465) := by
  have c47556 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.1
  have c47557 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.1
  have c47558 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.1
  have e_770_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_11
  simp only [← c47556, ← c47557, ← c47558] at e_770_11
  have hr := e_770_11
  linear_combination hr

theorem publicBatchWrapper86_f15055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 51) = a (.wire 79 7) * a (.virt 15466) := by
  have c47559 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.1
  have c47560 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.1
  have c47561 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.1
  have e_770_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_12
  simp only [← c47559, ← c47560, ← c47561] at e_770_12
  have hr := e_770_12
  linear_combination hr

theorem publicBatchWrapper86_f15056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 55) = a (.wire 79 7) * a (.virt 15467) := by
  have c47562 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47563 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47564 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_13
  simp only [← c47562, ← c47563, ← c47564] at e_770_13
  have hr := e_770_13
  linear_combination hr

theorem publicBatchWrapper86_f15057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 59) = a (.wire 79 7) * a (.virt 15468) := by
  have c47565 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47566 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47567 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_14
  simp only [← c47565, ← c47566, ← c47567] at e_770_14
  have hr := e_770_14
  linear_combination hr

theorem publicBatchWrapper86_f15058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 63) = a (.wire 79 7) * a (.virt 15469) := by
  have c47568 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47569 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47570 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_15
  simp only [← c47568, ← c47569, ← c47570] at e_770_15
  have hr := e_770_15
  linear_combination hr

theorem publicBatchWrapper86_f15059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 67) = a (.wire 79 7) * a (.virt 15470) := by
  have c47571 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47572 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47573 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_16
  simp only [← c47571, ← c47572, ← c47573] at e_770_16
  have hr := e_770_16
  linear_combination hr

theorem publicBatchWrapper86_f15060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 71) = a (.wire 79 7) * a (.virt 15471) := by
  have c47574 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47575 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47576 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_17
  simp only [← c47574, ← c47575, ← c47576] at e_770_17
  have hr := e_770_17
  linear_combination hr

theorem publicBatchWrapper86_f15061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 75) = a (.wire 79 7) * a (.virt 15472) := by
  have c47577 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47578 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47579 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_18
  simp only [← c47577, ← c47578, ← c47579] at e_770_18
  have hr := e_770_18
  linear_combination hr

theorem publicBatchWrapper86_f15062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 79) = a (.wire 79 7) * a (.virt 15473) := by
  have c47580 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47581 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47582 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_19
  simp only [← c47580, ← c47581, ← c47582] at e_770_19
  have hr := e_770_19
  linear_combination hr

theorem publicBatchWrapper86_f15063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 3) = a (.wire 79 7) * a (.virt 15474) := by
  have c47583 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47584 := (publicBatchWrapper86_copies1487 a h).1
  have c47585 := (publicBatchWrapper86_copies1487 a h).2.1
  have e_771_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_0
  simp only [← c47583, ← c47584, ← c47585] at e_771_0
  have hr := e_771_0
  linear_combination hr

theorem publicBatchWrapper86_f15064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 7) = a (.wire 79 7) * a (.virt 15475) := by
  have c47586 := (publicBatchWrapper86_copies1487 a h).2.2.1
  have c47587 := (publicBatchWrapper86_copies1487 a h).2.2.2.1
  have c47588 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.1
  have e_771_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_1
  simp only [← c47586, ← c47587, ← c47588] at e_771_1
  have hr := e_771_1
  linear_combination hr

theorem publicBatchWrapper86_f15065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 11) = a (.wire 79 7) * a (.virt 15476) := by
  have c47589 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.1
  have c47590 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.1
  have c47591 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.1
  have e_771_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_2
  simp only [← c47589, ← c47590, ← c47591] at e_771_2
  have hr := e_771_2
  linear_combination hr

theorem publicBatchWrapper86_f15066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 15) = a (.wire 79 7) * a (.virt 15477) := by
  have c47592 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.1
  have c47593 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.1
  have c47594 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_771_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_3
  simp only [← c47592, ← c47593, ← c47594] at e_771_3
  have hr := e_771_3
  linear_combination hr

theorem publicBatchWrapper86_f15067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 19) = a (.wire 79 7) * a (.virt 15478) := by
  have c47595 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47596 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47597 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_4
  simp only [← c47595, ← c47596, ← c47597] at e_771_4
  have hr := e_771_4
  linear_combination hr

theorem publicBatchWrapper86_f15068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 23) = a (.wire 79 7) * a (.virt 15479) := by
  have c47598 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47599 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47600 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_5
  simp only [← c47598, ← c47599, ← c47600] at e_771_5
  have hr := e_771_5
  linear_combination hr

theorem publicBatchWrapper86_f15069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 27) = a (.wire 79 7) * a (.virt 15480) := by
  have c47601 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47602 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47603 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_6
  simp only [← c47601, ← c47602, ← c47603] at e_771_6
  have hr := e_771_6
  linear_combination hr

theorem publicBatchWrapper86_f15070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 31) = a (.wire 79 7) * a (.virt 15481) := by
  have c47604 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47605 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47606 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_7
  simp only [← c47604, ← c47605, ← c47606] at e_771_7
  have hr := e_771_7
  linear_combination hr

theorem publicBatchWrapper86_f15071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 35) = a (.wire 79 7) * a (.virt 15482) := by
  have c47607 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47608 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47609 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_8
  simp only [← c47607, ← c47608, ← c47609] at e_771_8
  have hr := e_771_8
  linear_combination hr

theorem publicBatchWrapper86_f15072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 39) = a (.wire 79 7) * a (.virt 15483) := by
  have c47610 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47611 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47612 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_9
  simp only [← c47610, ← c47611, ← c47612] at e_771_9
  have hr := e_771_9
  linear_combination hr

theorem publicBatchWrapper86_f15073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 43) = a (.wire 79 7) * a (.virt 15484) := by
  have c47613 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47614 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47615 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_771_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_10
  simp only [← c47613, ← c47614, ← c47615] at e_771_10
  have hr := e_771_10
  linear_combination hr

theorem publicBatchWrapper86_f15074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 47) = a (.wire 79 7) * a (.virt 15485) := by
  have c47616 := (publicBatchWrapper86_copies1488 a h).1
  have c47617 := (publicBatchWrapper86_copies1488 a h).2.1
  have c47618 := (publicBatchWrapper86_copies1488 a h).2.2.1
  have e_771_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_11
  simp only [← c47616, ← c47617, ← c47618] at e_771_11
  have hr := e_771_11
  linear_combination hr

theorem publicBatchWrapper86_f15075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 51) = a (.wire 79 7) * a (.virt 15486) := by
  have c47619 := (publicBatchWrapper86_copies1488 a h).2.2.2.1
  have c47620 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.1
  have c47621 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.1
  have e_771_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_12
  simp only [← c47619, ← c47620, ← c47621] at e_771_12
  have hr := e_771_12
  linear_combination hr

theorem publicBatchWrapper86_f15076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 55) = a (.wire 79 7) * a (.virt 15487) := by
  have c47622 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.1
  have c47623 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.1
  have c47624 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.1
  have e_771_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_13
  simp only [← c47622, ← c47623, ← c47624] at e_771_13
  have hr := e_771_13
  linear_combination hr

theorem publicBatchWrapper86_f15077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 59) = a (.wire 79 7) * a (.virt 15488) := by
  have c47625 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.1
  have c47626 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47627 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_14
  simp only [← c47625, ← c47626, ← c47627] at e_771_14
  have hr := e_771_14
  linear_combination hr

theorem publicBatchWrapper86_f15078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 63) = a (.wire 79 7) * a (.virt 15489) := by
  have c47628 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47629 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47630 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_15
  simp only [← c47628, ← c47629, ← c47630] at e_771_15
  have hr := e_771_15
  linear_combination hr

theorem publicBatchWrapper86_f15079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 67) = a (.wire 79 7) * a (.virt 15490) := by
  have c47631 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47632 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47633 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_16
  simp only [← c47631, ← c47632, ← c47633] at e_771_16
  have hr := e_771_16
  linear_combination hr

theorem publicBatchWrapper86_f15080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 71) = a (.wire 79 7) * a (.virt 15491) := by
  have c47634 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47635 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47636 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_17
  simp only [← c47634, ← c47635, ← c47636] at e_771_17
  have hr := e_771_17
  linear_combination hr

theorem publicBatchWrapper86_f15081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 75) = a (.wire 79 7) * a (.virt 15492) := by
  have c47637 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47638 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47639 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_18
  simp only [← c47637, ← c47638, ← c47639] at e_771_18
  have hr := e_771_18
  linear_combination hr

theorem publicBatchWrapper86_f15082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 79) = a (.wire 79 7) * a (.virt 15493) := by
  have c47640 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47641 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47642 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_19
  simp only [← c47640, ← c47641, ← c47642] at e_771_19
  have hr := e_771_19
  linear_combination hr

theorem publicBatchWrapper86_f15083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 3) = a (.wire 79 7) * a (.virt 15494) := by
  have c47643 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47644 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47645 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_0
  simp only [← c47643, ← c47644, ← c47645] at e_772_0
  have hr := e_772_0
  linear_combination hr

theorem publicBatchWrapper86_f15084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 7) = a (.wire 79 7) * a (.virt 15495) := by
  have c47646 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47647 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47648 := (publicBatchWrapper86_copies1489 a h).1
  have e_772_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_1
  simp only [← c47646, ← c47647, ← c47648] at e_772_1
  have hr := e_772_1
  linear_combination hr

theorem publicBatchWrapper86_f15085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 11) = a (.wire 79 7) * a (.virt 15496) := by
  have c47649 := (publicBatchWrapper86_copies1489 a h).2.1
  have c47650 := (publicBatchWrapper86_copies1489 a h).2.2.1
  have c47651 := (publicBatchWrapper86_copies1489 a h).2.2.2.1
  have e_772_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_2
  simp only [← c47649, ← c47650, ← c47651] at e_772_2
  have hr := e_772_2
  linear_combination hr

theorem publicBatchWrapper86_f15086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 15) = a (.wire 79 7) * a (.virt 15497) := by
  have c47652 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.1
  have c47653 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.1
  have c47654 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.1
  have e_772_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_3
  simp only [← c47652, ← c47653, ← c47654] at e_772_3
  have hr := e_772_3
  linear_combination hr

theorem publicBatchWrapper86_f15087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 19) = a (.wire 79 7) * a (.virt 15498) := by
  have c47655 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.1
  have c47656 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.1
  have c47657 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.1
  have e_772_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_4
  simp only [← c47655, ← c47656, ← c47657] at e_772_4
  have hr := e_772_4
  linear_combination hr

theorem publicBatchWrapper86_f15088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 23) = a (.wire 79 7) * a (.virt 15499) := by
  have c47658 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47659 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47660 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_5
  simp only [← c47658, ← c47659, ← c47660] at e_772_5
  have hr := e_772_5
  linear_combination hr

theorem publicBatchWrapper86_f15089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 27) = a (.wire 79 7) * a (.virt 15500) := by
  have c47661 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47662 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47663 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_6
  simp only [← c47661, ← c47662, ← c47663] at e_772_6
  have hr := e_772_6
  linear_combination hr

theorem publicBatchWrapper86_f15090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 31) = a (.wire 79 7) * a (.virt 15501) := by
  have c47664 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47665 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47666 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_7
  simp only [← c47664, ← c47665, ← c47666] at e_772_7
  have hr := e_772_7
  linear_combination hr

theorem publicBatchWrapper86_f15091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 35) = a (.wire 79 7) * a (.virt 15502) := by
  have c47667 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47668 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47669 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_8
  simp only [← c47667, ← c47668, ← c47669] at e_772_8
  have hr := e_772_8
  linear_combination hr

theorem publicBatchWrapper86_f15092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 39) = a (.wire 79 7) * a (.virt 15503) := by
  have c47670 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47671 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47672 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_9
  simp only [← c47670, ← c47671, ← c47672] at e_772_9
  have hr := e_772_9
  linear_combination hr

theorem publicBatchWrapper86_f15093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 43) = a (.wire 79 7) * a (.virt 15504) := by
  have c47673 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47674 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47675 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_10
  simp only [← c47673, ← c47674, ← c47675] at e_772_10
  have hr := e_772_10
  linear_combination hr

theorem publicBatchWrapper86_f15094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 47) = a (.wire 79 7) * a (.virt 15505) := by
  have c47676 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47677 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47678 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_11
  simp only [← c47676, ← c47677, ← c47678] at e_772_11
  have hr := e_772_11
  linear_combination hr

theorem publicBatchWrapper86_f15095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 51) = a (.wire 79 7) * a (.virt 15506) := by
  have c47679 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47680 := (publicBatchWrapper86_copies1490 a h).1
  have c47681 := (publicBatchWrapper86_copies1490 a h).2.1
  have e_772_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_12
  simp only [← c47679, ← c47680, ← c47681] at e_772_12
  have hr := e_772_12
  linear_combination hr

theorem publicBatchWrapper86_f15096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 55) = a (.wire 79 7) * a (.virt 15507) := by
  have c47682 := (publicBatchWrapper86_copies1490 a h).2.2.1
  have c47683 := (publicBatchWrapper86_copies1490 a h).2.2.2.1
  have c47684 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.1
  have e_772_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_13
  simp only [← c47682, ← c47683, ← c47684] at e_772_13
  have hr := e_772_13
  linear_combination hr

theorem publicBatchWrapper86_f15097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 59) = a (.wire 79 7) * a (.virt 15508) := by
  have c47685 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.1
  have c47686 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.1
  have c47687 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.1
  have e_772_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_14
  simp only [← c47685, ← c47686, ← c47687] at e_772_14
  have hr := e_772_14
  linear_combination hr

theorem publicBatchWrapper86_f15098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 63) = a (.wire 79 7) * a (.virt 15509) := by
  have c47688 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.1
  have c47689 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.1
  have c47690 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_772_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_15
  simp only [← c47688, ← c47689, ← c47690] at e_772_15
  have hr := e_772_15
  linear_combination hr

theorem publicBatchWrapper86_f15099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 67) = a (.wire 79 7) * a (.virt 15510) := by
  have c47691 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47692 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47693 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_16
  simp only [← c47691, ← c47692, ← c47693] at e_772_16
  have hr := e_772_16
  linear_combination hr

theorem publicBatchWrapper86_f15100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 71) = a (.wire 79 7) * a (.virt 15511) := by
  have c47694 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47695 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47696 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_17
  simp only [← c47694, ← c47695, ← c47696] at e_772_17
  have hr := e_772_17
  linear_combination hr

theorem publicBatchWrapper86_f15101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 75) = a (.wire 79 7) * a (.virt 15512) := by
  have c47697 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47698 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47699 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_18
  simp only [← c47697, ← c47698, ← c47699] at e_772_18
  have hr := e_772_18
  linear_combination hr

theorem publicBatchWrapper86_f15102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 79) = a (.wire 79 7) * a (.virt 15513) := by
  have c47700 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47701 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47702 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_19
  simp only [← c47700, ← c47701, ← c47702] at e_772_19
  have hr := e_772_19
  linear_combination hr

theorem publicBatchWrapper86_f15103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 3) = a (.wire 79 7) * a (.virt 15514) := by
  have c47703 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47704 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47705 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_0
  simp only [← c47703, ← c47704, ← c47705] at e_773_0
  have hr := e_773_0
  linear_combination hr

theorem publicBatchWrapper86_f15104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 7) = a (.wire 79 7) * a (.virt 15515) := by
  have c47706 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47707 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47708 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_1
  simp only [← c47706, ← c47707, ← c47708] at e_773_1
  have hr := e_773_1
  linear_combination hr

theorem publicBatchWrapper86_f15105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 11) = a (.wire 79 7) * a (.virt 15516) := by
  have c47709 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47710 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47711 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_773_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_2
  simp only [← c47709, ← c47710, ← c47711] at e_773_2
  have hr := e_773_2
  linear_combination hr

theorem publicBatchWrapper86_f15106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 15) = a (.wire 79 7) * a (.virt 15517) := by
  have c47712 := (publicBatchWrapper86_copies1491 a h).1
  have c47713 := (publicBatchWrapper86_copies1491 a h).2.1
  have c47714 := (publicBatchWrapper86_copies1491 a h).2.2.1
  have e_773_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_3
  simp only [← c47712, ← c47713, ← c47714] at e_773_3
  have hr := e_773_3
  linear_combination hr

theorem publicBatchWrapper86_f15107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 19) = a (.wire 79 7) * a (.virt 15518) := by
  have c47715 := (publicBatchWrapper86_copies1491 a h).2.2.2.1
  have c47716 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.1
  have c47717 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.1
  have e_773_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_4
  simp only [← c47715, ← c47716, ← c47717] at e_773_4
  have hr := e_773_4
  linear_combination hr

theorem publicBatchWrapper86_f15108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 23) = a (.wire 79 7) * a (.virt 15519) := by
  have c47718 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.1
  have c47719 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.1
  have c47720 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.1
  have e_773_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_5
  simp only [← c47718, ← c47719, ← c47720] at e_773_5
  have hr := e_773_5
  linear_combination hr

theorem publicBatchWrapper86_f15109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 27) = a (.wire 79 7) * a (.virt 15520) := by
  have c47721 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.1
  have c47722 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47723 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_6
  simp only [← c47721, ← c47722, ← c47723] at e_773_6
  have hr := e_773_6
  linear_combination hr

theorem publicBatchWrapper86_f15110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 31) = a (.wire 79 7) * a (.virt 15521) := by
  have c47724 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47725 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47726 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_7
  simp only [← c47724, ← c47725, ← c47726] at e_773_7
  have hr := e_773_7
  linear_combination hr

theorem publicBatchWrapper86_f15111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 35) = a (.wire 79 7) * a (.virt 15522) := by
  have c47727 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47728 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47729 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_8
  simp only [← c47727, ← c47728, ← c47729] at e_773_8
  have hr := e_773_8
  linear_combination hr

theorem publicBatchWrapper86_f15112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 39) = a (.wire 79 7) * a (.virt 15523) := by
  have c47730 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47731 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47732 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_9
  simp only [← c47730, ← c47731, ← c47732] at e_773_9
  have hr := e_773_9
  linear_combination hr

theorem publicBatchWrapper86_f15113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 43) = a (.wire 79 7) * a (.virt 15524) := by
  have c47733 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47734 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47735 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_10
  simp only [← c47733, ← c47734, ← c47735] at e_773_10
  have hr := e_773_10
  linear_combination hr

theorem publicBatchWrapper86_f15114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 47) = a (.wire 79 7) * a (.virt 15525) := by
  have c47736 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47737 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47738 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_11
  simp only [← c47736, ← c47737, ← c47738] at e_773_11
  have hr := e_773_11
  linear_combination hr

theorem publicBatchWrapper86_f15115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 51) = a (.wire 79 7) * a (.virt 15526) := by
  have c47739 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47740 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47741 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_12
  simp only [← c47739, ← c47740, ← c47741] at e_773_12
  have hr := e_773_12
  linear_combination hr

theorem publicBatchWrapper86_f15116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 55) = a (.wire 79 7) * a (.virt 15527) := by
  have c47742 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47743 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47744 := (publicBatchWrapper86_copies1492 a h).1
  have e_773_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_13
  simp only [← c47742, ← c47743, ← c47744] at e_773_13
  have hr := e_773_13
  linear_combination hr

theorem publicBatchWrapper86_f15117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 59) = a (.wire 79 7) * a (.virt 15528) := by
  have c47745 := (publicBatchWrapper86_copies1492 a h).2.1
  have c47746 := (publicBatchWrapper86_copies1492 a h).2.2.1
  have c47747 := (publicBatchWrapper86_copies1492 a h).2.2.2.1
  have e_773_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_14
  simp only [← c47745, ← c47746, ← c47747] at e_773_14
  have hr := e_773_14
  linear_combination hr

theorem publicBatchWrapper86_f15118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 63) = a (.wire 79 7) * a (.virt 15529) := by
  have c47748 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.1
  have c47749 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.1
  have c47750 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.1
  have e_773_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_15
  simp only [← c47748, ← c47749, ← c47750] at e_773_15
  have hr := e_773_15
  linear_combination hr

theorem publicBatchWrapper86_f15119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 67) = a (.wire 79 7) * a (.virt 15530) := by
  have c47751 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.1
  have c47752 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.1
  have c47753 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.1
  have e_773_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_16
  simp only [← c47751, ← c47752, ← c47753] at e_773_16
  have hr := e_773_16
  linear_combination hr

theorem publicBatchWrapper86_f15120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 71) = a (.wire 79 7) * a (.virt 15531) := by
  have c47754 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47755 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47756 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_17
  simp only [← c47754, ← c47755, ← c47756] at e_773_17
  have hr := e_773_17
  linear_combination hr

theorem publicBatchWrapper86_f15121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 75) = a (.wire 79 7) * a (.virt 15532) := by
  have c47757 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47758 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47759 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_18
  simp only [← c47757, ← c47758, ← c47759] at e_773_18
  have hr := e_773_18
  linear_combination hr

theorem publicBatchWrapper86_f15122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 79) = a (.wire 79 7) * a (.virt 15533) := by
  have c47760 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47761 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47762 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_19
  simp only [← c47760, ← c47761, ← c47762] at e_773_19
  have hr := e_773_19
  linear_combination hr

theorem publicBatchWrapper86_f15123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 3) = a (.wire 79 7) * a (.virt 15534) := by
  have c47763 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47764 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47765 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_0
  simp only [← c47763, ← c47764, ← c47765] at e_774_0
  have hr := e_774_0
  linear_combination hr

theorem publicBatchWrapper86_f15124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 7) = a (.wire 79 7) * a (.virt 15535) := by
  have c47766 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47767 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47768 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_1
  simp only [← c47766, ← c47767, ← c47768] at e_774_1
  have hr := e_774_1
  linear_combination hr

theorem publicBatchWrapper86_f15125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 11) = a (.wire 79 7) * a (.virt 15536) := by
  have c47769 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47770 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47771 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_2
  simp only [← c47769, ← c47770, ← c47771] at e_774_2
  have hr := e_774_2
  linear_combination hr

theorem publicBatchWrapper86_f15126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 15) = a (.wire 79 7) * a (.virt 15537) := by
  have c47772 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47773 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47774 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_3
  simp only [← c47772, ← c47773, ← c47774] at e_774_3
  have hr := e_774_3
  linear_combination hr

theorem publicBatchWrapper86_f15127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 19) = a (.wire 79 7) * a (.virt 15538) := by
  have c47775 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47776 := (publicBatchWrapper86_copies1493 a h).1
  have c47777 := (publicBatchWrapper86_copies1493 a h).2.1
  have e_774_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_4
  simp only [← c47775, ← c47776, ← c47777] at e_774_4
  have hr := e_774_4
  linear_combination hr

theorem publicBatchWrapper86_f15128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 23) = a (.wire 79 7) * a (.virt 15539) := by
  have c47778 := (publicBatchWrapper86_copies1493 a h).2.2.1
  have c47779 := (publicBatchWrapper86_copies1493 a h).2.2.2.1
  have c47780 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.1
  have e_774_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_5
  simp only [← c47778, ← c47779, ← c47780] at e_774_5
  have hr := e_774_5
  linear_combination hr

theorem publicBatchWrapper86_f15129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 27) = a (.wire 79 7) * a (.virt 15540) := by
  have c47781 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.1
  have c47782 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.1
  have c47783 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.1
  have e_774_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_6
  simp only [← c47781, ← c47782, ← c47783] at e_774_6
  have hr := e_774_6
  linear_combination hr

theorem publicBatchWrapper86_f15130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 31) = a (.wire 79 7) * a (.virt 15541) := by
  have c47784 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.1
  have c47785 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.1
  have c47786 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_774_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_7
  simp only [← c47784, ← c47785, ← c47786] at e_774_7
  have hr := e_774_7
  linear_combination hr

theorem publicBatchWrapper86_f15131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 35) = a (.wire 79 7) * a (.virt 15542) := by
  have c47787 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47788 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47789 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_8
  simp only [← c47787, ← c47788, ← c47789] at e_774_8
  have hr := e_774_8
  linear_combination hr

theorem publicBatchWrapper86_f15132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 39) = a (.wire 79 7) * a (.virt 15543) := by
  have c47790 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47791 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47792 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_9
  simp only [← c47790, ← c47791, ← c47792] at e_774_9
  have hr := e_774_9
  linear_combination hr

theorem publicBatchWrapper86_f15133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 43) = a (.wire 79 7) * a (.virt 15544) := by
  have c47793 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47794 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47795 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_10
  simp only [← c47793, ← c47794, ← c47795] at e_774_10
  have hr := e_774_10
  linear_combination hr

theorem publicBatchWrapper86_f15134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 47) = a (.wire 79 7) * a (.virt 15545) := by
  have c47796 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47797 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47798 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_11
  simp only [← c47796, ← c47797, ← c47798] at e_774_11
  have hr := e_774_11
  linear_combination hr

theorem publicBatchWrapper86_f15135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 51) = a (.wire 79 7) * a (.virt 15546) := by
  have c47799 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47800 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47801 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_12
  simp only [← c47799, ← c47800, ← c47801] at e_774_12
  have hr := e_774_12
  linear_combination hr

theorem publicBatchWrapper86_f15136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 55) = a (.wire 79 7) * a (.virt 15547) := by
  have c47802 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47803 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47804 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_13
  simp only [← c47802, ← c47803, ← c47804] at e_774_13
  have hr := e_774_13
  linear_combination hr

theorem publicBatchWrapper86_f15137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 59) = a (.wire 79 7) * a (.virt 15548) := by
  have c47805 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47806 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47807 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_774_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_14
  simp only [← c47805, ← c47806, ← c47807] at e_774_14
  have hr := e_774_14
  linear_combination hr

theorem publicBatchWrapper86_f15138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 63) = a (.wire 79 7) * a (.virt 15549) := by
  have c47808 := (publicBatchWrapper86_copies1494 a h).1
  have c47809 := (publicBatchWrapper86_copies1494 a h).2.1
  have c47810 := (publicBatchWrapper86_copies1494 a h).2.2.1
  have e_774_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_15
  simp only [← c47808, ← c47809, ← c47810] at e_774_15
  have hr := e_774_15
  linear_combination hr

theorem publicBatchWrapper86_f15139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 67) = a (.wire 79 7) * a (.virt 15550) := by
  have c47811 := (publicBatchWrapper86_copies1494 a h).2.2.2.1
  have c47812 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.1
  have c47813 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.1
  have e_774_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_16
  simp only [← c47811, ← c47812, ← c47813] at e_774_16
  have hr := e_774_16
  linear_combination hr

theorem publicBatchWrapper86_f15140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 71) = a (.wire 79 7) * a (.virt 15551) := by
  have c47814 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.1
  have c47815 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.1
  have c47816 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.1
  have e_774_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_17
  simp only [← c47814, ← c47815, ← c47816] at e_774_17
  have hr := e_774_17
  linear_combination hr

theorem publicBatchWrapper86_f15141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 75) = a (.wire 79 7) * a (.virt 15552) := by
  have c47817 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.1
  have c47818 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47819 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_18
  simp only [← c47817, ← c47818, ← c47819] at e_774_18
  have hr := e_774_18
  linear_combination hr

theorem publicBatchWrapper86_f15142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 79) = a (.wire 79 7) * a (.virt 15553) := by
  have c47820 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47821 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47822 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_19
  simp only [← c47820, ← c47821, ← c47822] at e_774_19
  have hr := e_774_19
  linear_combination hr

theorem publicBatchWrapper86_f15143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 3) = a (.wire 79 7) * a (.virt 15554) := by
  have c47823 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47824 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47825 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_0
  simp only [← c47823, ← c47824, ← c47825] at e_775_0
  have hr := e_775_0
  linear_combination hr

theorem publicBatchWrapper86_f15144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 7) = a (.wire 79 7) * a (.virt 15555) := by
  have c47826 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47827 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47828 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_1
  simp only [← c47826, ← c47827, ← c47828] at e_775_1
  have hr := e_775_1
  linear_combination hr

theorem publicBatchWrapper86_f15145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 11) = a (.wire 79 7) * a (.virt 15556) := by
  have c47829 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47830 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47831 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_2
  simp only [← c47829, ← c47830, ← c47831] at e_775_2
  have hr := e_775_2
  linear_combination hr

theorem publicBatchWrapper86_f15146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 15) = a (.wire 79 7) * a (.virt 15557) := by
  have c47832 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47833 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47834 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_3
  simp only [← c47832, ← c47833, ← c47834] at e_775_3
  have hr := e_775_3
  linear_combination hr

theorem publicBatchWrapper86_f15147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 19) = a (.wire 79 7) * a (.virt 15558) := by
  have c47835 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47836 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47837 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_4
  simp only [← c47835, ← c47836, ← c47837] at e_775_4
  have hr := e_775_4
  linear_combination hr

theorem publicBatchWrapper86_f15148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 23) = a (.wire 79 7) * a (.virt 15559) := by
  have c47838 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47839 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47840 := (publicBatchWrapper86_copies1495 a h).1
  have e_775_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_5
  simp only [← c47838, ← c47839, ← c47840] at e_775_5
  have hr := e_775_5
  linear_combination hr

theorem publicBatchWrapper86_f15149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 27) = a (.wire 79 7) * a (.virt 15560) := by
  have c47841 := (publicBatchWrapper86_copies1495 a h).2.1
  have c47842 := (publicBatchWrapper86_copies1495 a h).2.2.1
  have c47843 := (publicBatchWrapper86_copies1495 a h).2.2.2.1
  have e_775_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_6
  simp only [← c47841, ← c47842, ← c47843] at e_775_6
  have hr := e_775_6
  linear_combination hr

theorem publicBatchWrapper86_f15150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 31) = a (.wire 79 7) * a (.virt 15561) := by
  have c47844 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.1
  have c47845 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.1
  have c47846 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.1
  have e_775_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_7
  simp only [← c47844, ← c47845, ← c47846] at e_775_7
  have hr := e_775_7
  linear_combination hr

theorem publicBatchWrapper86_f15151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 35) = a (.wire 79 7) * a (.virt 15562) := by
  have c47847 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.1
  have c47848 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.1
  have c47849 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.1
  have e_775_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_8
  simp only [← c47847, ← c47848, ← c47849] at e_775_8
  have hr := e_775_8
  linear_combination hr

theorem publicBatchWrapper86_f15152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 39) = a (.wire 79 7) * a (.virt 15563) := by
  have c47850 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47851 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47852 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_9
  simp only [← c47850, ← c47851, ← c47852] at e_775_9
  have hr := e_775_9
  linear_combination hr

theorem publicBatchWrapper86_f15153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 43) = a (.wire 79 7) * a (.virt 15564) := by
  have c47853 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47854 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47855 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_10
  simp only [← c47853, ← c47854, ← c47855] at e_775_10
  have hr := e_775_10
  linear_combination hr

theorem publicBatchWrapper86_f15154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 47) = a (.wire 79 7) * a (.virt 15565) := by
  have c47856 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47857 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47858 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_11
  simp only [← c47856, ← c47857, ← c47858] at e_775_11
  have hr := e_775_11
  linear_combination hr

theorem publicBatchWrapper86_f15155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 51) = a (.wire 79 7) * a (.virt 15566) := by
  have c47859 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47860 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47861 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_12
  simp only [← c47859, ← c47860, ← c47861] at e_775_12
  have hr := e_775_12
  linear_combination hr

theorem publicBatchWrapper86_f15156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 55) = a (.wire 79 7) * a (.virt 15567) := by
  have c47862 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47863 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47864 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_13
  simp only [← c47862, ← c47863, ← c47864] at e_775_13
  have hr := e_775_13
  linear_combination hr

theorem publicBatchWrapper86_f15157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 59) = a (.wire 79 7) * a (.virt 15568) := by
  have c47865 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47866 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47867 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_14
  simp only [← c47865, ← c47866, ← c47867] at e_775_14
  have hr := e_775_14
  linear_combination hr

theorem publicBatchWrapper86_f15158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 63) = a (.wire 79 7) * a (.virt 15569) := by
  have c47868 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47869 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47870 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_15
  simp only [← c47868, ← c47869, ← c47870] at e_775_15
  have hr := e_775_15
  linear_combination hr

theorem publicBatchWrapper86_f15159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 67) = a (.wire 79 43) * a (.virt 15610) := by
  have c47871 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47872 := (publicBatchWrapper86_copies1496 a h).1
  have c47873 := (publicBatchWrapper86_copies1496 a h).2.1
  have e_775_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_16
  simp only [← c47871, ← c47872, ← c47873] at e_775_16
  have hr := e_775_16
  linear_combination hr

theorem publicBatchWrapper86_f15160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 71) = a (.wire 79 43) * a (.virt 15611) := by
  have c47874 := (publicBatchWrapper86_copies1496 a h).2.2.1
  have c47875 := (publicBatchWrapper86_copies1496 a h).2.2.2.1
  have c47876 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.1
  have e_775_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_17
  simp only [← c47874, ← c47875, ← c47876] at e_775_17
  have hr := e_775_17
  linear_combination hr

theorem publicBatchWrapper86_f15161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 75) = a (.wire 79 43) * a (.virt 15612) := by
  have c47877 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.1
  have c47878 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.1
  have c47879 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.1
  have e_775_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_18
  simp only [← c47877, ← c47878, ← c47879] at e_775_18
  have hr := e_775_18
  linear_combination hr

theorem publicBatchWrapper86_f15162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 79) = a (.wire 79 43) * a (.virt 15613) := by
  have c47880 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.1
  have c47881 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.1
  have c47882 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_775_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_19
  simp only [← c47880, ← c47881, ← c47882] at e_775_19
  have hr := e_775_19
  linear_combination hr

theorem publicBatchWrapper86_f15163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 3) = a (.wire 79 43) * a (.virt 15614) := by
  have c47883 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47884 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47885 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_0
  simp only [← c47883, ← c47884, ← c47885] at e_776_0
  have hr := e_776_0
  linear_combination hr

theorem publicBatchWrapper86_f15164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 7) = a (.wire 79 43) * a (.virt 15615) := by
  have c47886 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47887 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47888 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_1
  simp only [← c47886, ← c47887, ← c47888] at e_776_1
  have hr := e_776_1
  linear_combination hr

theorem publicBatchWrapper86_f15165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 11) = a (.wire 79 43) * a (.virt 15616) := by
  have c47889 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47890 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47891 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_2
  simp only [← c47889, ← c47890, ← c47891] at e_776_2
  have hr := e_776_2
  linear_combination hr

theorem publicBatchWrapper86_f15166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 15) = a (.wire 79 43) * a (.virt 15617) := by
  have c47892 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47893 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47894 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_3
  simp only [← c47892, ← c47893, ← c47894] at e_776_3
  have hr := e_776_3
  linear_combination hr

theorem publicBatchWrapper86_f15167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 19) = a (.wire 79 43) * a (.virt 15618) := by
  have c47895 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47896 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47897 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_4
  simp only [← c47895, ← c47896, ← c47897] at e_776_4
  have hr := e_776_4
  linear_combination hr

theorem publicBatchWrapper86_f15168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 23) = a (.wire 79 43) * a (.virt 15619) := by
  have c47898 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47899 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47900 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_5
  simp only [← c47898, ← c47899, ← c47900] at e_776_5
  have hr := e_776_5
  linear_combination hr

theorem publicBatchWrapper86_f15169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 27) = a (.wire 79 43) * a (.virt 15620) := by
  have c47901 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47902 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47903 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_776_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_6
  simp only [← c47901, ← c47902, ← c47903] at e_776_6
  have hr := e_776_6
  linear_combination hr

theorem publicBatchWrapper86_f15170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 31) = a (.wire 79 43) * a (.virt 15621) := by
  have c47904 := (publicBatchWrapper86_copies1497 a h).1
  have c47905 := (publicBatchWrapper86_copies1497 a h).2.1
  have c47906 := (publicBatchWrapper86_copies1497 a h).2.2.1
  have e_776_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_7
  simp only [← c47904, ← c47905, ← c47906] at e_776_7
  have hr := e_776_7
  linear_combination hr

theorem publicBatchWrapper86_f15171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 35) = a (.wire 79 43) * a (.virt 15622) := by
  have c47907 := (publicBatchWrapper86_copies1497 a h).2.2.2.1
  have c47908 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.1
  have c47909 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.1
  have e_776_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_8
  simp only [← c47907, ← c47908, ← c47909] at e_776_8
  have hr := e_776_8
  linear_combination hr

theorem publicBatchWrapper86_f15172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 39) = a (.wire 79 43) * a (.virt 15623) := by
  have c47910 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.1
  have c47911 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.1
  have c47912 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.1
  have e_776_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_9
  simp only [← c47910, ← c47911, ← c47912] at e_776_9
  have hr := e_776_9
  linear_combination hr

theorem publicBatchWrapper86_f15173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 43) = a (.wire 79 43) * a (.virt 15624) := by
  have c47913 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.1
  have c47914 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47915 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_10
  simp only [← c47913, ← c47914, ← c47915] at e_776_10
  have hr := e_776_10
  linear_combination hr

theorem publicBatchWrapper86_f15174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 47) = a (.wire 79 43) * a (.virt 15625) := by
  have c47916 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47917 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47918 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_11
  simp only [← c47916, ← c47917, ← c47918] at e_776_11
  have hr := e_776_11
  linear_combination hr

theorem publicBatchWrapper86_f15175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 51) = a (.wire 79 43) * a (.virt 15626) := by
  have c47919 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47920 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47921 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_12
  simp only [← c47919, ← c47920, ← c47921] at e_776_12
  have hr := e_776_12
  linear_combination hr

theorem publicBatchWrapper86_f15176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 55) = a (.wire 79 43) * a (.virt 15627) := by
  have c47922 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47923 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47924 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_13
  simp only [← c47922, ← c47923, ← c47924] at e_776_13
  have hr := e_776_13
  linear_combination hr

theorem publicBatchWrapper86_f15177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 59) = a (.wire 79 43) * a (.virt 15628) := by
  have c47925 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47926 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47927 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_14
  simp only [← c47925, ← c47926, ← c47927] at e_776_14
  have hr := e_776_14
  linear_combination hr

theorem publicBatchWrapper86_f15178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 63) = a (.wire 79 43) * a (.virt 15629) := by
  have c47928 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47929 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47930 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_15
  simp only [← c47928, ← c47929, ← c47930] at e_776_15
  have hr := e_776_15
  linear_combination hr

theorem publicBatchWrapper86_f15179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 67) = a (.wire 79 43) * a (.virt 15630) := by
  have c47931 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47932 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47933 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_16
  simp only [← c47931, ← c47932, ← c47933] at e_776_16
  have hr := e_776_16
  linear_combination hr

theorem publicBatchWrapper86_f15180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 71) = a (.wire 79 43) * a (.virt 15631) := by
  have c47934 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47935 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47936 := (publicBatchWrapper86_copies1498 a h).1
  have e_776_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_17
  simp only [← c47934, ← c47935, ← c47936] at e_776_17
  have hr := e_776_17
  linear_combination hr

theorem publicBatchWrapper86_f15181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 75) = a (.wire 79 43) * a (.virt 15632) := by
  have c47937 := (publicBatchWrapper86_copies1498 a h).2.1
  have c47938 := (publicBatchWrapper86_copies1498 a h).2.2.1
  have c47939 := (publicBatchWrapper86_copies1498 a h).2.2.2.1
  have e_776_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_18
  simp only [← c47937, ← c47938, ← c47939] at e_776_18
  have hr := e_776_18
  linear_combination hr

theorem publicBatchWrapper86_f15182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 79) = a (.wire 79 43) * a (.virt 15633) := by
  have c47940 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.1
  have c47941 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.1
  have c47942 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.1
  have e_776_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_19
  simp only [← c47940, ← c47941, ← c47942] at e_776_19
  have hr := e_776_19
  linear_combination hr

theorem publicBatchWrapper86_f15183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 3) = a (.wire 79 43) * a (.virt 15634) := by
  have c47943 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.1
  have c47944 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.1
  have c47945 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.1
  have e_777_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_0
  simp only [← c47943, ← c47944, ← c47945] at e_777_0
  have hr := e_777_0
  linear_combination hr

theorem publicBatchWrapper86_f15184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 7) = a (.wire 79 43) * a (.virt 15635) := by
  have c47946 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47947 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47948 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_1
  simp only [← c47946, ← c47947, ← c47948] at e_777_1
  have hr := e_777_1
  linear_combination hr

theorem publicBatchWrapper86_f15185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 11) = a (.wire 79 43) * a (.virt 15636) := by
  have c47949 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47950 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47951 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_2
  simp only [← c47949, ← c47950, ← c47951] at e_777_2
  have hr := e_777_2
  linear_combination hr

theorem publicBatchWrapper86_f15186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 15) = a (.wire 79 43) * a (.virt 15637) := by
  have c47952 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47953 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47954 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_3
  simp only [← c47952, ← c47953, ← c47954] at e_777_3
  have hr := e_777_3
  linear_combination hr

theorem publicBatchWrapper86_f15187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 19) = a (.wire 79 43) * a (.virt 15638) := by
  have c47955 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47956 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47957 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_4
  simp only [← c47955, ← c47956, ← c47957] at e_777_4
  have hr := e_777_4
  linear_combination hr

theorem publicBatchWrapper86_f15188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 23) = a (.wire 79 43) * a (.virt 15639) := by
  have c47958 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47959 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47960 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_5
  simp only [← c47958, ← c47959, ← c47960] at e_777_5
  have hr := e_777_5
  linear_combination hr

theorem publicBatchWrapper86_f15189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 27) = a (.wire 79 43) * a (.virt 15640) := by
  have c47961 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47962 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47963 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_6
  simp only [← c47961, ← c47962, ← c47963] at e_777_6
  have hr := e_777_6
  linear_combination hr

theorem publicBatchWrapper86_f15190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 31) = a (.wire 79 43) * a (.virt 15641) := by
  have c47964 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47965 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47966 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_7
  simp only [← c47964, ← c47965, ← c47966] at e_777_7
  have hr := e_777_7
  linear_combination hr

theorem publicBatchWrapper86_f15191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 35) = a (.wire 79 43) * a (.virt 15642) := by
  have c47967 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47968 := (publicBatchWrapper86_copies1499 a h).1
  have c47969 := (publicBatchWrapper86_copies1499 a h).2.1
  have e_777_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_8
  simp only [← c47967, ← c47968, ← c47969] at e_777_8
  have hr := e_777_8
  linear_combination hr

theorem publicBatchWrapper86_f15192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 39) = a (.wire 79 43) * a (.virt 15643) := by
  have c47970 := (publicBatchWrapper86_copies1499 a h).2.2.1
  have c47971 := (publicBatchWrapper86_copies1499 a h).2.2.2.1
  have c47972 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.1
  have e_777_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_9
  simp only [← c47970, ← c47971, ← c47972] at e_777_9
  have hr := e_777_9
  linear_combination hr

theorem publicBatchWrapper86_f15193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 43) = a (.wire 79 43) * a (.virt 15644) := by
  have c47973 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.1
  have c47974 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.1
  have c47975 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.1
  have e_777_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_10
  simp only [← c47973, ← c47974, ← c47975] at e_777_10
  have hr := e_777_10
  linear_combination hr

theorem publicBatchWrapper86_f15194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 47) = a (.wire 79 43) * a (.virt 15645) := by
  have c47976 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.1
  have c47977 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.1
  have c47978 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_777_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_11
  simp only [← c47976, ← c47977, ← c47978] at e_777_11
  have hr := e_777_11
  linear_combination hr

theorem publicBatchWrapper86_f15195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 51) = a (.wire 79 43) * a (.virt 15646) := by
  have c47979 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47980 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47981 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_12
  simp only [← c47979, ← c47980, ← c47981] at e_777_12
  have hr := e_777_12
  linear_combination hr

theorem publicBatchWrapper86_f15196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 55) = a (.wire 79 43) * a (.virt 15647) := by
  have c47982 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47983 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47984 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_13
  simp only [← c47982, ← c47983, ← c47984] at e_777_13
  have hr := e_777_13
  linear_combination hr

theorem publicBatchWrapper86_f15197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 59) = a (.wire 79 43) * a (.virt 15648) := by
  have c47985 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47986 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47987 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_14
  simp only [← c47985, ← c47986, ← c47987] at e_777_14
  have hr := e_777_14
  linear_combination hr

theorem publicBatchWrapper86_f15198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 63) = a (.wire 79 43) * a (.virt 15649) := by
  have c47988 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47989 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47990 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_15
  simp only [← c47988, ← c47989, ← c47990] at e_777_15
  have hr := e_777_15
  linear_combination hr

theorem publicBatchWrapper86_f15199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 67) = a (.wire 79 43) * a (.virt 15650) := by
  have c47991 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47992 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47993 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_16
  simp only [← c47991, ← c47992, ← c47993] at e_777_16
  have hr := e_777_16
  linear_combination hr

theorem publicBatchWrapper86_f15200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 71) = a (.wire 79 43) * a (.virt 15651) := by
  have c47994 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47995 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47996 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_17
  simp only [← c47994, ← c47995, ← c47996] at e_777_17
  have hr := e_777_17
  linear_combination hr

theorem publicBatchWrapper86_f15201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 75) = a (.wire 79 43) * a (.virt 15652) := by
  have c47997 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47998 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47999 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_777_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_18
  simp only [← c47997, ← c47998, ← c47999] at e_777_18
  have hr := e_777_18
  linear_combination hr

theorem publicBatchWrapper86_f15202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 79) = a (.wire 79 43) * a (.virt 15653) := by
  have c48000 := (publicBatchWrapper86_copies1500 a h).1
  have c48001 := (publicBatchWrapper86_copies1500 a h).2.1
  have c48002 := (publicBatchWrapper86_copies1500 a h).2.2.1
  have e_777_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_19
  simp only [← c48000, ← c48001, ← c48002] at e_777_19
  have hr := e_777_19
  linear_combination hr

theorem publicBatchWrapper86_f15203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 3) = a (.wire 79 43) * a (.virt 15654) := by
  have c48003 := (publicBatchWrapper86_copies1500 a h).2.2.2.1
  have c48004 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.1
  have c48005 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.1
  have e_778_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_0
  simp only [← c48003, ← c48004, ← c48005] at e_778_0
  have hr := e_778_0
  linear_combination hr

theorem publicBatchWrapper86_f15204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 7) = a (.wire 79 43) * a (.virt 15655) := by
  have c48006 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.1
  have c48007 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.1
  have c48008 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.1
  have e_778_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_1
  simp only [← c48006, ← c48007, ← c48008] at e_778_1
  have hr := e_778_1
  linear_combination hr

theorem publicBatchWrapper86_f15205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 11) = a (.wire 79 43) * a (.virt 15656) := by
  have c48009 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.1
  have c48010 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48011 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_2
  simp only [← c48009, ← c48010, ← c48011] at e_778_2
  have hr := e_778_2
  linear_combination hr

theorem publicBatchWrapper86_f15206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 15) = a (.wire 79 43) * a (.virt 15657) := by
  have c48012 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48013 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48014 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_3
  simp only [← c48012, ← c48013, ← c48014] at e_778_3
  have hr := e_778_3
  linear_combination hr

theorem publicBatchWrapper86_f15207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 19) = a (.wire 79 43) * a (.virt 15658) := by
  have c48015 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48016 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48017 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_4
  simp only [← c48015, ← c48016, ← c48017] at e_778_4
  have hr := e_778_4
  linear_combination hr

theorem publicBatchWrapper86_f15208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 23) = a (.wire 79 43) * a (.virt 15659) := by
  have c48018 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48019 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48020 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_5
  simp only [← c48018, ← c48019, ← c48020] at e_778_5
  have hr := e_778_5
  linear_combination hr

theorem publicBatchWrapper86_f15209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 27) = a (.wire 79 43) * a (.virt 15660) := by
  have c48021 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48022 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48023 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_6
  simp only [← c48021, ← c48022, ← c48023] at e_778_6
  have hr := e_778_6
  linear_combination hr

theorem publicBatchWrapper86_f15210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 31) = a (.wire 79 43) * a (.virt 15661) := by
  have c48024 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48025 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48026 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_7
  simp only [← c48024, ← c48025, ← c48026] at e_778_7
  have hr := e_778_7
  linear_combination hr

theorem publicBatchWrapper86_f15211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 35) = a (.wire 79 43) * a (.virt 15662) := by
  have c48027 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48028 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48029 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_8
  simp only [← c48027, ← c48028, ← c48029] at e_778_8
  have hr := e_778_8
  linear_combination hr

theorem publicBatchWrapper86_f15212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 39) = a (.wire 79 43) * a (.virt 15663) := by
  have c48030 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48031 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48032 := (publicBatchWrapper86_copies1501 a h).1
  have e_778_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_9
  simp only [← c48030, ← c48031, ← c48032] at e_778_9
  have hr := e_778_9
  linear_combination hr

theorem publicBatchWrapper86_f15213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 43) = a (.wire 79 43) * a (.virt 15664) := by
  have c48033 := (publicBatchWrapper86_copies1501 a h).2.1
  have c48034 := (publicBatchWrapper86_copies1501 a h).2.2.1
  have c48035 := (publicBatchWrapper86_copies1501 a h).2.2.2.1
  have e_778_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_10
  simp only [← c48033, ← c48034, ← c48035] at e_778_10
  have hr := e_778_10
  linear_combination hr

theorem publicBatchWrapper86_f15214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 47) = a (.wire 79 43) * a (.virt 15665) := by
  have c48036 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.1
  have c48037 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.1
  have c48038 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.1
  have e_778_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_11
  simp only [← c48036, ← c48037, ← c48038] at e_778_11
  have hr := e_778_11
  linear_combination hr

theorem publicBatchWrapper86_f15215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 51) = a (.wire 79 43) * a (.virt 15666) := by
  have c48039 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.1
  have c48040 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.1
  have c48041 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.1
  have e_778_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_12
  simp only [← c48039, ← c48040, ← c48041] at e_778_12
  have hr := e_778_12
  linear_combination hr

theorem publicBatchWrapper86_f15216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 55) = a (.wire 79 43) * a (.virt 15667) := by
  have c48042 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48043 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48044 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_13
  simp only [← c48042, ← c48043, ← c48044] at e_778_13
  have hr := e_778_13
  linear_combination hr

theorem publicBatchWrapper86_f15217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 59) = a (.wire 79 43) * a (.virt 15668) := by
  have c48045 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48046 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48047 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_14
  simp only [← c48045, ← c48046, ← c48047] at e_778_14
  have hr := e_778_14
  linear_combination hr

theorem publicBatchWrapper86_f15218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 63) = a (.wire 79 43) * a (.virt 15669) := by
  have c48048 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48049 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48050 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_15
  simp only [← c48048, ← c48049, ← c48050] at e_778_15
  have hr := e_778_15
  linear_combination hr

theorem publicBatchWrapper86_f15219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 67) = a (.wire 79 43) * a (.virt 15670) := by
  have c48051 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48052 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48053 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_16
  simp only [← c48051, ← c48052, ← c48053] at e_778_16
  have hr := e_778_16
  linear_combination hr

theorem publicBatchWrapper86_f15220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 71) = a (.wire 79 43) * a (.virt 15671) := by
  have c48054 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48055 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48056 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_17
  simp only [← c48054, ← c48055, ← c48056] at e_778_17
  have hr := e_778_17
  linear_combination hr

theorem publicBatchWrapper86_f15221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 75) = a (.wire 79 43) * a (.virt 15672) := by
  have c48057 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48058 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48059 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_18
  simp only [← c48057, ← c48058, ← c48059] at e_778_18
  have hr := e_778_18
  linear_combination hr

theorem publicBatchWrapper86_f15222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 79) = a (.wire 79 43) * a (.virt 15673) := by
  have c48060 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48061 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48062 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_19
  simp only [← c48060, ← c48061, ← c48062] at e_778_19
  have hr := e_778_19
  linear_combination hr

theorem publicBatchWrapper86_f15223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 3) = a (.wire 79 43) * a (.virt 15674) := by
  have c48063 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48064 := (publicBatchWrapper86_copies1502 a h).1
  have c48065 := (publicBatchWrapper86_copies1502 a h).2.1
  have e_779_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_0
  simp only [← c48063, ← c48064, ← c48065] at e_779_0
  have hr := e_779_0
  linear_combination hr

theorem publicBatchWrapper86_f15224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 7) = a (.wire 79 43) * a (.virt 15675) := by
  have c48066 := (publicBatchWrapper86_copies1502 a h).2.2.1
  have c48067 := (publicBatchWrapper86_copies1502 a h).2.2.2.1
  have c48068 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.1
  have e_779_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_1
  simp only [← c48066, ← c48067, ← c48068] at e_779_1
  have hr := e_779_1
  linear_combination hr

theorem publicBatchWrapper86_f15225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 11) = a (.wire 79 43) * a (.virt 15676) := by
  have c48069 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.1
  have c48070 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.1
  have c48071 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.1
  have e_779_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_2
  simp only [← c48069, ← c48070, ← c48071] at e_779_2
  have hr := e_779_2
  linear_combination hr

theorem publicBatchWrapper86_f15226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 15) = a (.wire 79 43) * a (.virt 15677) := by
  have c48072 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.1
  have c48073 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.1
  have c48074 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_779_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_3
  simp only [← c48072, ← c48073, ← c48074] at e_779_3
  have hr := e_779_3
  linear_combination hr

theorem publicBatchWrapper86_f15227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 19) = a (.wire 79 43) * a (.virt 15678) := by
  have c48075 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48076 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48077 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_4
  simp only [← c48075, ← c48076, ← c48077] at e_779_4
  have hr := e_779_4
  linear_combination hr

theorem publicBatchWrapper86_f15228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 23) = a (.wire 79 43) * a (.virt 15679) := by
  have c48078 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48079 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48080 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_5
  simp only [← c48078, ← c48079, ← c48080] at e_779_5
  have hr := e_779_5
  linear_combination hr

theorem publicBatchWrapper86_f15229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 27) = a (.wire 79 43) * a (.virt 15680) := by
  have c48081 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48082 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48083 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_6
  simp only [← c48081, ← c48082, ← c48083] at e_779_6
  have hr := e_779_6
  linear_combination hr

theorem publicBatchWrapper86_f15230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 31) = a (.wire 79 43) * a (.virt 15681) := by
  have c48084 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48085 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48086 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_7
  simp only [← c48084, ← c48085, ← c48086] at e_779_7
  have hr := e_779_7
  linear_combination hr

theorem publicBatchWrapper86_f15231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 35) = a (.wire 79 43) * a (.virt 15682) := by
  have c48087 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48088 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48089 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_8
  simp only [← c48087, ← c48088, ← c48089] at e_779_8
  have hr := e_779_8
  linear_combination hr

theorem publicBatchWrapper86_f15232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 39) = a (.wire 79 43) * a (.virt 15683) := by
  have c48090 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48091 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48092 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_9
  simp only [← c48090, ← c48091, ← c48092] at e_779_9
  have hr := e_779_9
  linear_combination hr

theorem publicBatchWrapper86_f15233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 43) = a (.wire 79 43) * a (.virt 15684) := by
  have c48093 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48094 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48095 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_779_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_10
  simp only [← c48093, ← c48094, ← c48095] at e_779_10
  have hr := e_779_10
  linear_combination hr

theorem publicBatchWrapper86_f15234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 47) = a (.wire 79 43) * a (.virt 15685) := by
  have c48096 := (publicBatchWrapper86_copies1503 a h).1
  have c48097 := (publicBatchWrapper86_copies1503 a h).2.1
  have c48098 := (publicBatchWrapper86_copies1503 a h).2.2.1
  have e_779_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_11
  simp only [← c48096, ← c48097, ← c48098] at e_779_11
  have hr := e_779_11
  linear_combination hr

theorem publicBatchWrapper86_f15235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 51) = a (.wire 79 43) * a (.virt 15686) := by
  have c48099 := (publicBatchWrapper86_copies1503 a h).2.2.2.1
  have c48100 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.1
  have c48101 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.1
  have e_779_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_12
  simp only [← c48099, ← c48100, ← c48101] at e_779_12
  have hr := e_779_12
  linear_combination hr

theorem publicBatchWrapper86_f15236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 55) = a (.wire 79 43) * a (.virt 15687) := by
  have c48102 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.1
  have c48103 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.1
  have c48104 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.1
  have e_779_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_13
  simp only [← c48102, ← c48103, ← c48104] at e_779_13
  have hr := e_779_13
  linear_combination hr

theorem publicBatchWrapper86_f15237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 59) = a (.wire 79 43) * a (.virt 15688) := by
  have c48105 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.1
  have c48106 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48107 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_14
  simp only [← c48105, ← c48106, ← c48107] at e_779_14
  have hr := e_779_14
  linear_combination hr

theorem publicBatchWrapper86_f15238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 63) = a (.wire 79 43) * a (.virt 15689) := by
  have c48108 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48109 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48110 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_15
  simp only [← c48108, ← c48109, ← c48110] at e_779_15
  have hr := e_779_15
  linear_combination hr

theorem publicBatchWrapper86_f15239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 67) = a (.wire 79 43) * a (.virt 15690) := by
  have c48111 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48112 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48113 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_16
  simp only [← c48111, ← c48112, ← c48113] at e_779_16
  have hr := e_779_16
  linear_combination hr

theorem publicBatchWrapper86_f15240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 71) = a (.wire 79 43) * a (.virt 15691) := by
  have c48114 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48115 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48116 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_17
  simp only [← c48114, ← c48115, ← c48116] at e_779_17
  have hr := e_779_17
  linear_combination hr

theorem publicBatchWrapper86_f15241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 75) = a (.wire 79 43) * a (.virt 15692) := by
  have c48117 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48118 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48119 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_18
  simp only [← c48117, ← c48118, ← c48119] at e_779_18
  have hr := e_779_18
  linear_combination hr

theorem publicBatchWrapper86_f15242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 79) = a (.wire 79 43) * a (.virt 15693) := by
  have c48120 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48121 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48122 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_19
  simp only [← c48120, ← c48121, ← c48122] at e_779_19
  have hr := e_779_19
  linear_combination hr

theorem publicBatchWrapper86_f15243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 3) = a (.wire 79 43) * a (.virt 15694) := by
  have c48123 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48124 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48125 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_0
  simp only [← c48123, ← c48124, ← c48125] at e_780_0
  have hr := e_780_0
  linear_combination hr

theorem publicBatchWrapper86_f15244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 7) = a (.wire 79 43) * a (.virt 15695) := by
  have c48126 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48127 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48128 := (publicBatchWrapper86_copies1504 a h).1
  have e_780_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_1
  simp only [← c48126, ← c48127, ← c48128] at e_780_1
  have hr := e_780_1
  linear_combination hr

theorem publicBatchWrapper86_f15245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 11) = a (.wire 79 43) * a (.virt 15696) := by
  have c48129 := (publicBatchWrapper86_copies1504 a h).2.1
  have c48130 := (publicBatchWrapper86_copies1504 a h).2.2.1
  have c48131 := (publicBatchWrapper86_copies1504 a h).2.2.2.1
  have e_780_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_2
  simp only [← c48129, ← c48130, ← c48131] at e_780_2
  have hr := e_780_2
  linear_combination hr

theorem publicBatchWrapper86_f15246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 15) = a (.wire 79 43) * a (.virt 15697) := by
  have c48132 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.1
  have c48133 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.1
  have c48134 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.1
  have e_780_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_3
  simp only [← c48132, ← c48133, ← c48134] at e_780_3
  have hr := e_780_3
  linear_combination hr

theorem publicBatchWrapper86_f15247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 19) = a (.wire 79 43) * a (.virt 15698) := by
  have c48135 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.1
  have c48136 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.1
  have c48137 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.1
  have e_780_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_4
  simp only [← c48135, ← c48136, ← c48137] at e_780_4
  have hr := e_780_4
  linear_combination hr

theorem publicBatchWrapper86_f15248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 23) = a (.wire 79 43) * a (.virt 15699) := by
  have c48138 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48139 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48140 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_5
  simp only [← c48138, ← c48139, ← c48140] at e_780_5
  have hr := e_780_5
  linear_combination hr

theorem publicBatchWrapper86_f15249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 27) = a (.wire 79 43) * a (.virt 15700) := by
  have c48141 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48142 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48143 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_6
  simp only [← c48141, ← c48142, ← c48143] at e_780_6
  have hr := e_780_6
  linear_combination hr

theorem publicBatchWrapper86_f15250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 31) = a (.wire 79 43) * a (.virt 15701) := by
  have c48144 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48145 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48146 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_7
  simp only [← c48144, ← c48145, ← c48146] at e_780_7
  have hr := e_780_7
  linear_combination hr

theorem publicBatchWrapper86_f15251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 35) = a (.wire 79 43) * a (.virt 15702) := by
  have c48147 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48148 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48149 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_8
  simp only [← c48147, ← c48148, ← c48149] at e_780_8
  have hr := e_780_8
  linear_combination hr

theorem publicBatchWrapper86_f15252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 39) = a (.wire 79 43) * a (.virt 15703) := by
  have c48150 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48151 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48152 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_9
  simp only [← c48150, ← c48151, ← c48152] at e_780_9
  have hr := e_780_9
  linear_combination hr

theorem publicBatchWrapper86_f15253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 43) = a (.wire 79 43) * a (.virt 15704) := by
  have c48153 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48154 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48155 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_10
  simp only [← c48153, ← c48154, ← c48155] at e_780_10
  have hr := e_780_10
  linear_combination hr

theorem publicBatchWrapper86_f15254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 47) = a (.wire 79 43) * a (.virt 15705) := by
  have c48156 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48157 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48158 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_11
  simp only [← c48156, ← c48157, ← c48158] at e_780_11
  have hr := e_780_11
  linear_combination hr

theorem publicBatchWrapper86_f15255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 51) = a (.wire 79 43) * a (.virt 15706) := by
  have c48159 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48160 := (publicBatchWrapper86_copies1505 a h).1
  have c48161 := (publicBatchWrapper86_copies1505 a h).2.1
  have e_780_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_12
  simp only [← c48159, ← c48160, ← c48161] at e_780_12
  have hr := e_780_12
  linear_combination hr

theorem publicBatchWrapper86_f15256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 55) = a (.wire 79 43) * a (.virt 15707) := by
  have c48162 := (publicBatchWrapper86_copies1505 a h).2.2.1
  have c48163 := (publicBatchWrapper86_copies1505 a h).2.2.2.1
  have c48164 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.1
  have e_780_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_13
  simp only [← c48162, ← c48163, ← c48164] at e_780_13
  have hr := e_780_13
  linear_combination hr

theorem publicBatchWrapper86_f15257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 59) = a (.wire 79 43) * a (.virt 15708) := by
  have c48165 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.1
  have c48166 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.1
  have c48167 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.1
  have e_780_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_14
  simp only [← c48165, ← c48166, ← c48167] at e_780_14
  have hr := e_780_14
  linear_combination hr

theorem publicBatchWrapper86_f15258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 63) = a (.wire 79 43) * a (.virt 15709) := by
  have c48168 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.1
  have c48169 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.1
  have c48170 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_780_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_15
  simp only [← c48168, ← c48169, ← c48170] at e_780_15
  have hr := e_780_15
  linear_combination hr

theorem publicBatchWrapper86_f15259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 67) = a (.wire 79 43) * a (.virt 15710) := by
  have c48171 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48172 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48173 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_16
  simp only [← c48171, ← c48172, ← c48173] at e_780_16
  have hr := e_780_16
  linear_combination hr

theorem publicBatchWrapper86_f15260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 71) = a (.wire 79 43) * a (.virt 15711) := by
  have c48174 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48175 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48176 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_17
  simp only [← c48174, ← c48175, ← c48176] at e_780_17
  have hr := e_780_17
  linear_combination hr

theorem publicBatchWrapper86_f15261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 75) = a (.wire 79 43) * a (.virt 15712) := by
  have c48177 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48178 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48179 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_18
  simp only [← c48177, ← c48178, ← c48179] at e_780_18
  have hr := e_780_18
  linear_combination hr

theorem publicBatchWrapper86_f15262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 79) = a (.wire 79 43) * a (.virt 15713) := by
  have c48180 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48181 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48182 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_19
  simp only [← c48180, ← c48181, ← c48182] at e_780_19
  have hr := e_780_19
  linear_combination hr

theorem publicBatchWrapper86_f15263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 3) = a (.wire 79 43) * a (.virt 15714) := by
  have c48183 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48184 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48185 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_0
  simp only [← c48183, ← c48184, ← c48185] at e_781_0
  have hr := e_781_0
  linear_combination hr

theorem publicBatchWrapper86_f15264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 7) = a (.wire 79 43) * a (.virt 15715) := by
  have c48186 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48187 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48188 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_1
  simp only [← c48186, ← c48187, ← c48188] at e_781_1
  have hr := e_781_1
  linear_combination hr

theorem publicBatchWrapper86_f15265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 11) = a (.wire 79 43) * a (.virt 15716) := by
  have c48189 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48190 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48191 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_781_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_2
  simp only [← c48189, ← c48190, ← c48191] at e_781_2
  have hr := e_781_2
  linear_combination hr

theorem publicBatchWrapper86_f15266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 15) = a (.wire 79 43) * a (.virt 15717) := by
  have c48192 := (publicBatchWrapper86_copies1506 a h).1
  have c48193 := (publicBatchWrapper86_copies1506 a h).2.1
  have c48194 := (publicBatchWrapper86_copies1506 a h).2.2.1
  have e_781_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_3
  simp only [← c48192, ← c48193, ← c48194] at e_781_3
  have hr := e_781_3
  linear_combination hr

theorem publicBatchWrapper86_f15267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 19) = a (.wire 79 43) * a (.virt 15718) := by
  have c48195 := (publicBatchWrapper86_copies1506 a h).2.2.2.1
  have c48196 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.1
  have c48197 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.1
  have e_781_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_4
  simp only [← c48195, ← c48196, ← c48197] at e_781_4
  have hr := e_781_4
  linear_combination hr

theorem publicBatchWrapper86_f15268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 23) = a (.wire 79 43) * a (.virt 15719) := by
  have c48198 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.1
  have c48199 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.1
  have c48200 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.1
  have e_781_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_5
  simp only [← c48198, ← c48199, ← c48200] at e_781_5
  have hr := e_781_5
  linear_combination hr

theorem publicBatchWrapper86_f15269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 27) = a (.wire 79 43) * a (.virt 15720) := by
  have c48201 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.1
  have c48202 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48203 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_6
  simp only [← c48201, ← c48202, ← c48203] at e_781_6
  have hr := e_781_6
  linear_combination hr

theorem publicBatchWrapper86_f15270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 31) = a (.wire 79 43) * a (.virt 15721) := by
  have c48204 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48205 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48206 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_7
  simp only [← c48204, ← c48205, ← c48206] at e_781_7
  have hr := e_781_7
  linear_combination hr

theorem publicBatchWrapper86_f15271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 35) = a (.wire 79 43) * a (.virt 15722) := by
  have c48207 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48208 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48209 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_8
  simp only [← c48207, ← c48208, ← c48209] at e_781_8
  have hr := e_781_8
  linear_combination hr

theorem publicBatchWrapper86_f15272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 39) = a (.wire 79 43) * a (.virt 15723) := by
  have c48210 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48211 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48212 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_9
  simp only [← c48210, ← c48211, ← c48212] at e_781_9
  have hr := e_781_9
  linear_combination hr

theorem publicBatchWrapper86_f15273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 43) = a (.wire 79 43) * a (.virt 15724) := by
  have c48213 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48214 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48215 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_10
  simp only [← c48213, ← c48214, ← c48215] at e_781_10
  have hr := e_781_10
  linear_combination hr

theorem publicBatchWrapper86_f15274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 47) = a (.wire 79 43) * a (.virt 15725) := by
  have c48216 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48217 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48218 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_11
  simp only [← c48216, ← c48217, ← c48218] at e_781_11
  have hr := e_781_11
  linear_combination hr

theorem publicBatchWrapper86_f15275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 51) = a (.wire 79 43) * a (.virt 15726) := by
  have c48219 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48220 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48221 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_12
  simp only [← c48219, ← c48220, ← c48221] at e_781_12
  have hr := e_781_12
  linear_combination hr

theorem publicBatchWrapper86_f15276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 55) = a (.wire 79 43) * a (.virt 15727) := by
  have c48222 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48223 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48224 := (publicBatchWrapper86_copies1507 a h).1
  have e_781_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_13
  simp only [← c48222, ← c48223, ← c48224] at e_781_13
  have hr := e_781_13
  linear_combination hr

theorem publicBatchWrapper86_f15277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 59) = a (.wire 79 43) * a (.virt 15728) := by
  have c48225 := (publicBatchWrapper86_copies1507 a h).2.1
  have c48226 := (publicBatchWrapper86_copies1507 a h).2.2.1
  have c48227 := (publicBatchWrapper86_copies1507 a h).2.2.2.1
  have e_781_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_14
  simp only [← c48225, ← c48226, ← c48227] at e_781_14
  have hr := e_781_14
  linear_combination hr

theorem publicBatchWrapper86_f15278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 63) = a (.wire 79 43) * a (.virt 15729) := by
  have c48228 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.1
  have c48229 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.1
  have c48230 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.1
  have e_781_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_15
  simp only [← c48228, ← c48229, ← c48230] at e_781_15
  have hr := e_781_15
  linear_combination hr

theorem publicBatchWrapper86_f15279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 67) = a (.wire 79 43) * a (.virt 15730) := by
  have c48231 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.1
  have c48232 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.1
  have c48233 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.1
  have e_781_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_16
  simp only [← c48231, ← c48232, ← c48233] at e_781_16
  have hr := e_781_16
  linear_combination hr

theorem publicBatchWrapper86_f15280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 71) = a (.wire 79 43) * a (.virt 15731) := by
  have c48234 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48235 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48236 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_17
  simp only [← c48234, ← c48235, ← c48236] at e_781_17
  have hr := e_781_17
  linear_combination hr

theorem publicBatchWrapper86_f15281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 75) = a (.wire 79 43) * a (.virt 15732) := by
  have c48237 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48238 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48239 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_18
  simp only [← c48237, ← c48238, ← c48239] at e_781_18
  have hr := e_781_18
  linear_combination hr

theorem publicBatchWrapper86_f15282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 79) = a (.wire 79 43) * a (.virt 15733) := by
  have c48240 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48241 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48242 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_19
  simp only [← c48240, ← c48241, ← c48242] at e_781_19
  have hr := e_781_19
  linear_combination hr

theorem publicBatchWrapper86_f15283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 3) = a (.wire 79 43) * a (.virt 15734) := by
  have c48243 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48244 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48245 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_0
  simp only [← c48243, ← c48244, ← c48245] at e_782_0
  have hr := e_782_0
  linear_combination hr

theorem publicBatchWrapper86_f15284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 7) = a (.wire 79 43) * a (.virt 15735) := by
  have c48246 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48247 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48248 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_1
  simp only [← c48246, ← c48247, ← c48248] at e_782_1
  have hr := e_782_1
  linear_combination hr

theorem publicBatchWrapper86_f15285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 11) = a (.wire 79 43) * a (.virt 15736) := by
  have c48249 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48250 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48251 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_2
  simp only [← c48249, ← c48250, ← c48251] at e_782_2
  have hr := e_782_2
  linear_combination hr

theorem publicBatchWrapper86_f15286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 15) = a (.wire 79 43) * a (.virt 15737) := by
  have c48252 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48253 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48254 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_3
  simp only [← c48252, ← c48253, ← c48254] at e_782_3
  have hr := e_782_3
  linear_combination hr

theorem publicBatchWrapper86_f15287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 19) = a (.wire 79 43) * a (.virt 15738) := by
  have c48255 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48256 := (publicBatchWrapper86_copies1508 a h).1
  have c48257 := (publicBatchWrapper86_copies1508 a h).2.1
  have e_782_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_4
  simp only [← c48255, ← c48256, ← c48257] at e_782_4
  have hr := e_782_4
  linear_combination hr

theorem publicBatchWrapper86_f15288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 23) = a (.wire 79 43) * a (.virt 15739) := by
  have c48258 := (publicBatchWrapper86_copies1508 a h).2.2.1
  have c48259 := (publicBatchWrapper86_copies1508 a h).2.2.2.1
  have c48260 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.1
  have e_782_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_5
  simp only [← c48258, ← c48259, ← c48260] at e_782_5
  have hr := e_782_5
  linear_combination hr

theorem publicBatchWrapper86_f15289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 27) = a (.wire 79 43) * a (.virt 15740) := by
  have c48261 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.1
  have c48262 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.1
  have c48263 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.1
  have e_782_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_6
  simp only [← c48261, ← c48262, ← c48263] at e_782_6
  have hr := e_782_6
  linear_combination hr

theorem publicBatchWrapper86_f15290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 31) = a (.wire 79 43) * a (.virt 15741) := by
  have c48264 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.1
  have c48265 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.1
  have c48266 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_782_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_7
  simp only [← c48264, ← c48265, ← c48266] at e_782_7
  have hr := e_782_7
  linear_combination hr

theorem publicBatchWrapper86_f15291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 35) = a (.wire 79 43) * a (.virt 15742) := by
  have c48267 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48268 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48269 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_8
  simp only [← c48267, ← c48268, ← c48269] at e_782_8
  have hr := e_782_8
  linear_combination hr

theorem publicBatchWrapper86_f15292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 39) = a (.wire 79 43) * a (.virt 15743) := by
  have c48270 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48271 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48272 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_9
  simp only [← c48270, ← c48271, ← c48272] at e_782_9
  have hr := e_782_9
  linear_combination hr

theorem publicBatchWrapper86_f15293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 43) = a (.wire 79 43) * a (.virt 15744) := by
  have c48273 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48274 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48275 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_10
  simp only [← c48273, ← c48274, ← c48275] at e_782_10
  have hr := e_782_10
  linear_combination hr

theorem publicBatchWrapper86_f15294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 47) = a (.wire 79 43) * a (.virt 15745) := by
  have c48276 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48277 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48278 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_11
  simp only [← c48276, ← c48277, ← c48278] at e_782_11
  have hr := e_782_11
  linear_combination hr

theorem publicBatchWrapper86_f15295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 51) = a (.wire 79 43) * a (.virt 15746) := by
  have c48279 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48280 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48281 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_12
  simp only [← c48279, ← c48280, ← c48281] at e_782_12
  have hr := e_782_12
  linear_combination hr

theorem publicBatchWrapper86_f15296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 55) = a (.wire 79 43) * a (.virt 15747) := by
  have c48282 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48283 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48284 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_13
  simp only [← c48282, ← c48283, ← c48284] at e_782_13
  have hr := e_782_13
  linear_combination hr

theorem publicBatchWrapper86_f15297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 59) = a (.wire 79 43) * a (.virt 15748) := by
  have c48285 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48286 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48287 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_782_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_14
  simp only [← c48285, ← c48286, ← c48287] at e_782_14
  have hr := e_782_14
  linear_combination hr

theorem publicBatchWrapper86_f15298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 63) = a (.wire 79 43) * a (.virt 15749) := by
  have c48288 := (publicBatchWrapper86_copies1509 a h).1
  have c48289 := (publicBatchWrapper86_copies1509 a h).2.1
  have c48290 := (publicBatchWrapper86_copies1509 a h).2.2.1
  have e_782_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_15
  simp only [← c48288, ← c48289, ← c48290] at e_782_15
  have hr := e_782_15
  linear_combination hr

theorem publicBatchWrapper86_f15299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 67) = a (.wire 79 43) * a (.virt 15750) := by
  have c48291 := (publicBatchWrapper86_copies1509 a h).2.2.2.1
  have c48292 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.1
  have c48293 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.1
  have e_782_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_16
  simp only [← c48291, ← c48292, ← c48293] at e_782_16
  have hr := e_782_16
  linear_combination hr

theorem publicBatchWrapper86_f15300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 71) = a (.wire 79 43) * a (.virt 15751) := by
  have c48294 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.1
  have c48295 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.1
  have c48296 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.1
  have e_782_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_17
  simp only [← c48294, ← c48295, ← c48296] at e_782_17
  have hr := e_782_17
  linear_combination hr

theorem publicBatchWrapper86_f15301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 75) = a (.wire 79 43) * a (.virt 15752) := by
  have c48297 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.1
  have c48298 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48299 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_18
  simp only [← c48297, ← c48298, ← c48299] at e_782_18
  have hr := e_782_18
  linear_combination hr

theorem publicBatchWrapper86_f15302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 79) = a (.wire 79 43) * a (.virt 15753) := by
  have c48300 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48301 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48302 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_19
  simp only [← c48300, ← c48301, ← c48302] at e_782_19
  have hr := e_782_19
  linear_combination hr

theorem publicBatchWrapper86_f15303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 3) = a (.wire 79 43) * a (.virt 15754) := by
  have c48303 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48304 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48305 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_0
  simp only [← c48303, ← c48304, ← c48305] at e_783_0
  have hr := e_783_0
  linear_combination hr

theorem publicBatchWrapper86_f15304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 7) = a (.wire 79 43) * a (.virt 15755) := by
  have c48306 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48307 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48308 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_1
  simp only [← c48306, ← c48307, ← c48308] at e_783_1
  have hr := e_783_1
  linear_combination hr

theorem publicBatchWrapper86_f15305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 11) = a (.wire 79 43) * a (.virt 15756) := by
  have c48309 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48310 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48311 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_2
  simp only [← c48309, ← c48310, ← c48311] at e_783_2
  have hr := e_783_2
  linear_combination hr

theorem publicBatchWrapper86_f15306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 15) = a (.wire 79 43) * a (.virt 15757) := by
  have c48312 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48313 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48314 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_3
  simp only [← c48312, ← c48313, ← c48314] at e_783_3
  have hr := e_783_3
  linear_combination hr

theorem publicBatchWrapper86_f15307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 19) = a (.wire 79 43) * a (.virt 15758) := by
  have c48315 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48316 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48317 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_4
  simp only [← c48315, ← c48316, ← c48317] at e_783_4
  have hr := e_783_4
  linear_combination hr

theorem publicBatchWrapper86_f15308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 23) = a (.wire 79 43) * a (.virt 15759) := by
  have c48318 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48319 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48320 := (publicBatchWrapper86_copies1510 a h).1
  have e_783_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_5
  simp only [← c48318, ← c48319, ← c48320] at e_783_5
  have hr := e_783_5
  linear_combination hr

theorem publicBatchWrapper86_f15309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 27) = a (.wire 79 43) * a (.virt 15760) := by
  have c48321 := (publicBatchWrapper86_copies1510 a h).2.1
  have c48322 := (publicBatchWrapper86_copies1510 a h).2.2.1
  have c48323 := (publicBatchWrapper86_copies1510 a h).2.2.2.1
  have e_783_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_6
  simp only [← c48321, ← c48322, ← c48323] at e_783_6
  have hr := e_783_6
  linear_combination hr

theorem publicBatchWrapper86_f15310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 31) = a (.wire 79 43) * a (.virt 15761) := by
  have c48324 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.1
  have c48325 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.1
  have c48326 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.1
  have e_783_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_7
  simp only [← c48324, ← c48325, ← c48326] at e_783_7
  have hr := e_783_7
  linear_combination hr

theorem publicBatchWrapper86_f15311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 35) = a (.wire 79 43) * a (.virt 15762) := by
  have c48327 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.1
  have c48328 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.1
  have c48329 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.1
  have e_783_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_8
  simp only [← c48327, ← c48328, ← c48329] at e_783_8
  have hr := e_783_8
  linear_combination hr

theorem publicBatchWrapper86_f15312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 39) = a (.wire 79 43) * a (.virt 15763) := by
  have c48330 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48331 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48332 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_9
  simp only [← c48330, ← c48331, ← c48332] at e_783_9
  have hr := e_783_9
  linear_combination hr

theorem publicBatchWrapper86_f15313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 43) = a (.wire 79 43) * a (.virt 15764) := by
  have c48333 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48334 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48335 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_10
  simp only [← c48333, ← c48334, ← c48335] at e_783_10
  have hr := e_783_10
  linear_combination hr

theorem publicBatchWrapper86_f15314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 47) = a (.wire 79 43) * a (.virt 15765) := by
  have c48336 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48337 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48338 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_11
  simp only [← c48336, ← c48337, ← c48338] at e_783_11
  have hr := e_783_11
  linear_combination hr

theorem publicBatchWrapper86_f15315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 51) = a (.wire 79 43) * a (.virt 15766) := by
  have c48339 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48340 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48341 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_12
  simp only [← c48339, ← c48340, ← c48341] at e_783_12
  have hr := e_783_12
  linear_combination hr

theorem publicBatchWrapper86_f15316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 55) = a (.wire 79 43) * a (.virt 15767) := by
  have c48342 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48343 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48344 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_13
  simp only [← c48342, ← c48343, ← c48344] at e_783_13
  have hr := e_783_13
  linear_combination hr

theorem publicBatchWrapper86_f15317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 59) = a (.wire 79 43) * a (.virt 15768) := by
  have c48345 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48346 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48347 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_14
  simp only [← c48345, ← c48346, ← c48347] at e_783_14
  have hr := e_783_14
  linear_combination hr

theorem publicBatchWrapper86_f15318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 63) = a (.wire 79 43) * a (.virt 15769) := by
  have c48348 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48349 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48350 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_15
  simp only [← c48348, ← c48349, ← c48350] at e_783_15
  have hr := e_783_15
  linear_combination hr

theorem publicBatchWrapper86_f15319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 67) = a (.wire 79 79) * a (.virt 15810) := by
  have c48351 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48352 := (publicBatchWrapper86_copies1511 a h).1
  have c48353 := (publicBatchWrapper86_copies1511 a h).2.1
  have e_783_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_16
  simp only [← c48351, ← c48352, ← c48353] at e_783_16
  have hr := e_783_16
  linear_combination hr

theorem publicBatchWrapper86_f15320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 71) = a (.wire 79 79) * a (.virt 15811) := by
  have c48354 := (publicBatchWrapper86_copies1511 a h).2.2.1
  have c48355 := (publicBatchWrapper86_copies1511 a h).2.2.2.1
  have c48356 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.1
  have e_783_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_17
  simp only [← c48354, ← c48355, ← c48356] at e_783_17
  have hr := e_783_17
  linear_combination hr

theorem publicBatchWrapper86_f15321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 75) = a (.wire 79 79) * a (.virt 15812) := by
  have c48357 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.1
  have c48358 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.1
  have c48359 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.1
  have e_783_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_18
  simp only [← c48357, ← c48358, ← c48359] at e_783_18
  have hr := e_783_18
  linear_combination hr

theorem publicBatchWrapper86_f15322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 79) = a (.wire 79 79) * a (.virt 15813) := by
  have c48360 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.1
  have c48361 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.1
  have c48362 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_783_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_19
  simp only [← c48360, ← c48361, ← c48362] at e_783_19
  have hr := e_783_19
  linear_combination hr

theorem publicBatchWrapper86_f15323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 3) = a (.wire 79 79) * a (.virt 15814) := by
  have c48363 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48364 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48365 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_0
  simp only [← c48363, ← c48364, ← c48365] at e_784_0
  have hr := e_784_0
  linear_combination hr

theorem publicBatchWrapper86_f15324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 7) = a (.wire 79 79) * a (.virt 15815) := by
  have c48366 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48367 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48368 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_1
  simp only [← c48366, ← c48367, ← c48368] at e_784_1
  have hr := e_784_1
  linear_combination hr

theorem publicBatchWrapper86_f15325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 11) = a (.wire 79 79) * a (.virt 15816) := by
  have c48369 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48370 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48371 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_2
  simp only [← c48369, ← c48370, ← c48371] at e_784_2
  have hr := e_784_2
  linear_combination hr

theorem publicBatchWrapper86_f15326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 15) = a (.wire 79 79) * a (.virt 15817) := by
  have c48372 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48373 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48374 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_3
  simp only [← c48372, ← c48373, ← c48374] at e_784_3
  have hr := e_784_3
  linear_combination hr

theorem publicBatchWrapper86_f15327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 19) = a (.wire 79 79) * a (.virt 15818) := by
  have c48375 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48376 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48377 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_4
  simp only [← c48375, ← c48376, ← c48377] at e_784_4
  have hr := e_784_4
  linear_combination hr

theorem publicBatchWrapper86_f15328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 23) = a (.wire 79 79) * a (.virt 15819) := by
  have c48378 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48379 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48380 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_5
  simp only [← c48378, ← c48379, ← c48380] at e_784_5
  have hr := e_784_5
  linear_combination hr

theorem publicBatchWrapper86_f15329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 27) = a (.wire 79 79) * a (.virt 15820) := by
  have c48381 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48382 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48383 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_784_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_6
  simp only [← c48381, ← c48382, ← c48383] at e_784_6
  have hr := e_784_6
  linear_combination hr

theorem publicBatchWrapper86_f15330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 31) = a (.wire 79 79) * a (.virt 15821) := by
  have c48384 := (publicBatchWrapper86_copies1512 a h).1
  have c48385 := (publicBatchWrapper86_copies1512 a h).2.1
  have c48386 := (publicBatchWrapper86_copies1512 a h).2.2.1
  have e_784_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_7
  simp only [← c48384, ← c48385, ← c48386] at e_784_7
  have hr := e_784_7
  linear_combination hr

theorem publicBatchWrapper86_f15331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 35) = a (.wire 79 79) * a (.virt 15822) := by
  have c48387 := (publicBatchWrapper86_copies1512 a h).2.2.2.1
  have c48388 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.1
  have c48389 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.1
  have e_784_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_8
  simp only [← c48387, ← c48388, ← c48389] at e_784_8
  have hr := e_784_8
  linear_combination hr

theorem publicBatchWrapper86_f15332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 39) = a (.wire 79 79) * a (.virt 15823) := by
  have c48390 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.1
  have c48391 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.1
  have c48392 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.1
  have e_784_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_9
  simp only [← c48390, ← c48391, ← c48392] at e_784_9
  have hr := e_784_9
  linear_combination hr

theorem publicBatchWrapper86_f15333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 43) = a (.wire 79 79) * a (.virt 15824) := by
  have c48393 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.1
  have c48394 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48395 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_10
  simp only [← c48393, ← c48394, ← c48395] at e_784_10
  have hr := e_784_10
  linear_combination hr

theorem publicBatchWrapper86_f15334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 47) = a (.wire 79 79) * a (.virt 15825) := by
  have c48396 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48397 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48398 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_11
  simp only [← c48396, ← c48397, ← c48398] at e_784_11
  have hr := e_784_11
  linear_combination hr

theorem publicBatchWrapper86_f15335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 51) = a (.wire 79 79) * a (.virt 15826) := by
  have c48399 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48400 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48401 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_12
  simp only [← c48399, ← c48400, ← c48401] at e_784_12
  have hr := e_784_12
  linear_combination hr

theorem publicBatchWrapper86_f15336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 55) = a (.wire 79 79) * a (.virt 15827) := by
  have c48402 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48403 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48404 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_13
  simp only [← c48402, ← c48403, ← c48404] at e_784_13
  have hr := e_784_13
  linear_combination hr

theorem publicBatchWrapper86_f15337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 59) = a (.wire 79 79) * a (.virt 15828) := by
  have c48405 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48406 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48407 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_14
  simp only [← c48405, ← c48406, ← c48407] at e_784_14
  have hr := e_784_14
  linear_combination hr

theorem publicBatchWrapper86_f15338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 63) = a (.wire 79 79) * a (.virt 15829) := by
  have c48408 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48409 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48410 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_15
  simp only [← c48408, ← c48409, ← c48410] at e_784_15
  have hr := e_784_15
  linear_combination hr

theorem publicBatchWrapper86_f15339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 67) = a (.wire 79 79) * a (.virt 15830) := by
  have c48411 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48412 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48413 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_16
  simp only [← c48411, ← c48412, ← c48413] at e_784_16
  have hr := e_784_16
  linear_combination hr

theorem publicBatchWrapper86_f15340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 71) = a (.wire 79 79) * a (.virt 15831) := by
  have c48414 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48415 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48416 := (publicBatchWrapper86_copies1513 a h).1
  have e_784_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_17
  simp only [← c48414, ← c48415, ← c48416] at e_784_17
  have hr := e_784_17
  linear_combination hr

theorem publicBatchWrapper86_f15341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 75) = a (.wire 79 79) * a (.virt 15832) := by
  have c48417 := (publicBatchWrapper86_copies1513 a h).2.1
  have c48418 := (publicBatchWrapper86_copies1513 a h).2.2.1
  have c48419 := (publicBatchWrapper86_copies1513 a h).2.2.2.1
  have e_784_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_18
  simp only [← c48417, ← c48418, ← c48419] at e_784_18
  have hr := e_784_18
  linear_combination hr

theorem publicBatchWrapper86_f15342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 79) = a (.wire 79 79) * a (.virt 15833) := by
  have c48420 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.1
  have c48421 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.1
  have c48422 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.1
  have e_784_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_19
  simp only [← c48420, ← c48421, ← c48422] at e_784_19
  have hr := e_784_19
  linear_combination hr

theorem publicBatchWrapper86_f15343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 3) = a (.wire 79 79) * a (.virt 15834) := by
  have c48423 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.1
  have c48424 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.1
  have c48425 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.1
  have e_785_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_0
  simp only [← c48423, ← c48424, ← c48425] at e_785_0
  have hr := e_785_0
  linear_combination hr

theorem publicBatchWrapper86_f15344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 7) = a (.wire 79 79) * a (.virt 15835) := by
  have c48426 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48427 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48428 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_1
  simp only [← c48426, ← c48427, ← c48428] at e_785_1
  have hr := e_785_1
  linear_combination hr

theorem publicBatchWrapper86_f15345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 11) = a (.wire 79 79) * a (.virt 15836) := by
  have c48429 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48430 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48431 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_2
  simp only [← c48429, ← c48430, ← c48431] at e_785_2
  have hr := e_785_2
  linear_combination hr

theorem publicBatchWrapper86_f15346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 15) = a (.wire 79 79) * a (.virt 15837) := by
  have c48432 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48433 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48434 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_3
  simp only [← c48432, ← c48433, ← c48434] at e_785_3
  have hr := e_785_3
  linear_combination hr

theorem publicBatchWrapper86_f15347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 19) = a (.wire 79 79) * a (.virt 15838) := by
  have c48435 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48436 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48437 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_4
  simp only [← c48435, ← c48436, ← c48437] at e_785_4
  have hr := e_785_4
  linear_combination hr

theorem publicBatchWrapper86_f15348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 23) = a (.wire 79 79) * a (.virt 15839) := by
  have c48438 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48439 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48440 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_5
  simp only [← c48438, ← c48439, ← c48440] at e_785_5
  have hr := e_785_5
  linear_combination hr

theorem publicBatchWrapper86_f15349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 27) = a (.wire 79 79) * a (.virt 15840) := by
  have c48441 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48442 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48443 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_6
  simp only [← c48441, ← c48442, ← c48443] at e_785_6
  have hr := e_785_6
  linear_combination hr

theorem publicBatchWrapper86_f15350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 31) = a (.wire 79 79) * a (.virt 15841) := by
  have c48444 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48445 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48446 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_7
  simp only [← c48444, ← c48445, ← c48446] at e_785_7
  have hr := e_785_7
  linear_combination hr

theorem publicBatchWrapper86_f15351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 35) = a (.wire 79 79) * a (.virt 15842) := by
  have c48447 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48448 := (publicBatchWrapper86_copies1514 a h).1
  have c48449 := (publicBatchWrapper86_copies1514 a h).2.1
  have e_785_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_8
  simp only [← c48447, ← c48448, ← c48449] at e_785_8
  have hr := e_785_8
  linear_combination hr

theorem publicBatchWrapper86_f15352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 39) = a (.wire 79 79) * a (.virt 15843) := by
  have c48450 := (publicBatchWrapper86_copies1514 a h).2.2.1
  have c48451 := (publicBatchWrapper86_copies1514 a h).2.2.2.1
  have c48452 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.1
  have e_785_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_9
  simp only [← c48450, ← c48451, ← c48452] at e_785_9
  have hr := e_785_9
  linear_combination hr

theorem publicBatchWrapper86_f15353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 43) = a (.wire 79 79) * a (.virt 15844) := by
  have c48453 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.1
  have c48454 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.1
  have c48455 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.1
  have e_785_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_10
  simp only [← c48453, ← c48454, ← c48455] at e_785_10
  have hr := e_785_10
  linear_combination hr

theorem publicBatchWrapper86_f15354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 47) = a (.wire 79 79) * a (.virt 15845) := by
  have c48456 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.1
  have c48457 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.1
  have c48458 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_785_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_11
  simp only [← c48456, ← c48457, ← c48458] at e_785_11
  have hr := e_785_11
  linear_combination hr

theorem publicBatchWrapper86_f15355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 51) = a (.wire 79 79) * a (.virt 15846) := by
  have c48459 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48460 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48461 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_12
  simp only [← c48459, ← c48460, ← c48461] at e_785_12
  have hr := e_785_12
  linear_combination hr

theorem publicBatchWrapper86_f15356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 55) = a (.wire 79 79) * a (.virt 15847) := by
  have c48462 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48463 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48464 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_13
  simp only [← c48462, ← c48463, ← c48464] at e_785_13
  have hr := e_785_13
  linear_combination hr

theorem publicBatchWrapper86_f15357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 59) = a (.wire 79 79) * a (.virt 15848) := by
  have c48465 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48466 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48467 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_14
  simp only [← c48465, ← c48466, ← c48467] at e_785_14
  have hr := e_785_14
  linear_combination hr

theorem publicBatchWrapper86_f15358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 63) = a (.wire 79 79) * a (.virt 15849) := by
  have c48468 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48469 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48470 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_15
  simp only [← c48468, ← c48469, ← c48470] at e_785_15
  have hr := e_785_15
  linear_combination hr

theorem publicBatchWrapper86_f15359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 67) = a (.wire 79 79) * a (.virt 15850) := by
  have c48471 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48472 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48473 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_16
  simp only [← c48471, ← c48472, ← c48473] at e_785_16
  have hr := e_785_16
  linear_combination hr

theorem publicBatchWrapper86_f15360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 71) = a (.wire 79 79) * a (.virt 15851) := by
  have c48474 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48475 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48476 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_17
  simp only [← c48474, ← c48475, ← c48476] at e_785_17
  have hr := e_785_17
  linear_combination hr

theorem publicBatchWrapper86_f15361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 75) = a (.wire 79 79) * a (.virt 15852) := by
  have c48477 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48478 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48479 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_785_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_18
  simp only [← c48477, ← c48478, ← c48479] at e_785_18
  have hr := e_785_18
  linear_combination hr

theorem publicBatchWrapper86_f15362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 79) = a (.wire 79 79) * a (.virt 15853) := by
  have c48480 := (publicBatchWrapper86_copies1515 a h).1
  have c48481 := (publicBatchWrapper86_copies1515 a h).2.1
  have c48482 := (publicBatchWrapper86_copies1515 a h).2.2.1
  have e_785_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_19
  simp only [← c48480, ← c48481, ← c48482] at e_785_19
  have hr := e_785_19
  linear_combination hr

theorem publicBatchWrapper86_f15363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 3) = a (.wire 79 79) * a (.virt 15854) := by
  have c48483 := (publicBatchWrapper86_copies1515 a h).2.2.2.1
  have c48484 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.1
  have c48485 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.1
  have e_786_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_0
  simp only [← c48483, ← c48484, ← c48485] at e_786_0
  have hr := e_786_0
  linear_combination hr

theorem publicBatchWrapper86_f15364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 7) = a (.wire 79 79) * a (.virt 15855) := by
  have c48486 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.1
  have c48487 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.1
  have c48488 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.1
  have e_786_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_1
  simp only [← c48486, ← c48487, ← c48488] at e_786_1
  have hr := e_786_1
  linear_combination hr

theorem publicBatchWrapper86_f15365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 11) = a (.wire 79 79) * a (.virt 15856) := by
  have c48489 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.1
  have c48490 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48491 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_2
  simp only [← c48489, ← c48490, ← c48491] at e_786_2
  have hr := e_786_2
  linear_combination hr

theorem publicBatchWrapper86_f15366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 15) = a (.wire 79 79) * a (.virt 15857) := by
  have c48492 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48493 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48494 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_3
  simp only [← c48492, ← c48493, ← c48494] at e_786_3
  have hr := e_786_3
  linear_combination hr

theorem publicBatchWrapper86_f15367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 19) = a (.wire 79 79) * a (.virt 15858) := by
  have c48495 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48496 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48497 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_4
  simp only [← c48495, ← c48496, ← c48497] at e_786_4
  have hr := e_786_4
  linear_combination hr

theorem publicBatchWrapper86_f15368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 23) = a (.wire 79 79) * a (.virt 15859) := by
  have c48498 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48499 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48500 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_5
  simp only [← c48498, ← c48499, ← c48500] at e_786_5
  have hr := e_786_5
  linear_combination hr

theorem publicBatchWrapper86_f15369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 27) = a (.wire 79 79) * a (.virt 15860) := by
  have c48501 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48502 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48503 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_6
  simp only [← c48501, ← c48502, ← c48503] at e_786_6
  have hr := e_786_6
  linear_combination hr

theorem publicBatchWrapper86_f15370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 31) = a (.wire 79 79) * a (.virt 15861) := by
  have c48504 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48505 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48506 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_7
  simp only [← c48504, ← c48505, ← c48506] at e_786_7
  have hr := e_786_7
  linear_combination hr

theorem publicBatchWrapper86_f15371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 35) = a (.wire 79 79) * a (.virt 15862) := by
  have c48507 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48508 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48509 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_8
  simp only [← c48507, ← c48508, ← c48509] at e_786_8
  have hr := e_786_8
  linear_combination hr

theorem publicBatchWrapper86_f15372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 39) = a (.wire 79 79) * a (.virt 15863) := by
  have c48510 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48511 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48512 := (publicBatchWrapper86_copies1516 a h).1
  have e_786_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_9
  simp only [← c48510, ← c48511, ← c48512] at e_786_9
  have hr := e_786_9
  linear_combination hr

theorem publicBatchWrapper86_f15373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 43) = a (.wire 79 79) * a (.virt 15864) := by
  have c48513 := (publicBatchWrapper86_copies1516 a h).2.1
  have c48514 := (publicBatchWrapper86_copies1516 a h).2.2.1
  have c48515 := (publicBatchWrapper86_copies1516 a h).2.2.2.1
  have e_786_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_10
  simp only [← c48513, ← c48514, ← c48515] at e_786_10
  have hr := e_786_10
  linear_combination hr

theorem publicBatchWrapper86_f15374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 47) = a (.wire 79 79) * a (.virt 15865) := by
  have c48516 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.1
  have c48517 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.1
  have c48518 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.1
  have e_786_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_11
  simp only [← c48516, ← c48517, ← c48518] at e_786_11
  have hr := e_786_11
  linear_combination hr

theorem publicBatchWrapper86_f15375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 51) = a (.wire 79 79) * a (.virt 15866) := by
  have c48519 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.1
  have c48520 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.1
  have c48521 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.1
  have e_786_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_12
  simp only [← c48519, ← c48520, ← c48521] at e_786_12
  have hr := e_786_12
  linear_combination hr

theorem publicBatchWrapper86_f15376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 55) = a (.wire 79 79) * a (.virt 15867) := by
  have c48522 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48523 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48524 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_13
  simp only [← c48522, ← c48523, ← c48524] at e_786_13
  have hr := e_786_13
  linear_combination hr

theorem publicBatchWrapper86_f15377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 59) = a (.wire 79 79) * a (.virt 15868) := by
  have c48525 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48526 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48527 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_14
  simp only [← c48525, ← c48526, ← c48527] at e_786_14
  have hr := e_786_14
  linear_combination hr

theorem publicBatchWrapper86_f15378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 63) = a (.wire 79 79) * a (.virt 15869) := by
  have c48528 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48529 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48530 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_15
  simp only [← c48528, ← c48529, ← c48530] at e_786_15
  have hr := e_786_15
  linear_combination hr

theorem publicBatchWrapper86_f15379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 67) = a (.wire 79 79) * a (.virt 15870) := by
  have c48531 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48532 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48533 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_16
  simp only [← c48531, ← c48532, ← c48533] at e_786_16
  have hr := e_786_16
  linear_combination hr

theorem publicBatchWrapper86_f15380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 71) = a (.wire 79 79) * a (.virt 15871) := by
  have c48534 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48535 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48536 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_17
  simp only [← c48534, ← c48535, ← c48536] at e_786_17
  have hr := e_786_17
  linear_combination hr

theorem publicBatchWrapper86_f15381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 75) = a (.wire 79 79) * a (.virt 15872) := by
  have c48537 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48538 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48539 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_18
  simp only [← c48537, ← c48538, ← c48539] at e_786_18
  have hr := e_786_18
  linear_combination hr

theorem publicBatchWrapper86_f15382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 79) = a (.wire 79 79) * a (.virt 15873) := by
  have c48540 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48541 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48542 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_19
  simp only [← c48540, ← c48541, ← c48542] at e_786_19
  have hr := e_786_19
  linear_combination hr

theorem publicBatchWrapper86_f15383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 3) = a (.wire 79 79) * a (.virt 15874) := by
  have c48543 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48544 := (publicBatchWrapper86_copies1517 a h).1
  have c48545 := (publicBatchWrapper86_copies1517 a h).2.1
  have e_787_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_0
  simp only [← c48543, ← c48544, ← c48545] at e_787_0
  have hr := e_787_0
  linear_combination hr

theorem publicBatchWrapper86_f15384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 7) = a (.wire 79 79) * a (.virt 15875) := by
  have c48546 := (publicBatchWrapper86_copies1517 a h).2.2.1
  have c48547 := (publicBatchWrapper86_copies1517 a h).2.2.2.1
  have c48548 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.1
  have e_787_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_1
  simp only [← c48546, ← c48547, ← c48548] at e_787_1
  have hr := e_787_1
  linear_combination hr

theorem publicBatchWrapper86_f15385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 11) = a (.wire 79 79) * a (.virt 15876) := by
  have c48549 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.1
  have c48550 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.1
  have c48551 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.1
  have e_787_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_2
  simp only [← c48549, ← c48550, ← c48551] at e_787_2
  have hr := e_787_2
  linear_combination hr

theorem publicBatchWrapper86_f15386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 15) = a (.wire 79 79) * a (.virt 15877) := by
  have c48552 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.1
  have c48553 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.1
  have c48554 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_787_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_3
  simp only [← c48552, ← c48553, ← c48554] at e_787_3
  have hr := e_787_3
  linear_combination hr

theorem publicBatchWrapper86_f15387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 19) = a (.wire 79 79) * a (.virt 15878) := by
  have c48555 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48556 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48557 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_4
  simp only [← c48555, ← c48556, ← c48557] at e_787_4
  have hr := e_787_4
  linear_combination hr

theorem publicBatchWrapper86_f15388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 23) = a (.wire 79 79) * a (.virt 15879) := by
  have c48558 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48559 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48560 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_5
  simp only [← c48558, ← c48559, ← c48560] at e_787_5
  have hr := e_787_5
  linear_combination hr

theorem publicBatchWrapper86_f15389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 27) = a (.wire 79 79) * a (.virt 15880) := by
  have c48561 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48562 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48563 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_6
  simp only [← c48561, ← c48562, ← c48563] at e_787_6
  have hr := e_787_6
  linear_combination hr

theorem publicBatchWrapper86_f15390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 31) = a (.wire 79 79) * a (.virt 15881) := by
  have c48564 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48565 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48566 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_7
  simp only [← c48564, ← c48565, ← c48566] at e_787_7
  have hr := e_787_7
  linear_combination hr

theorem publicBatchWrapper86_f15391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 35) = a (.wire 79 79) * a (.virt 15882) := by
  have c48567 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48568 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48569 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_8
  simp only [← c48567, ← c48568, ← c48569] at e_787_8
  have hr := e_787_8
  linear_combination hr

theorem publicBatchWrapper86_f15392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 39) = a (.wire 79 79) * a (.virt 15883) := by
  have c48570 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48571 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48572 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_9
  simp only [← c48570, ← c48571, ← c48572] at e_787_9
  have hr := e_787_9
  linear_combination hr

theorem publicBatchWrapper86_f15393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 43) = a (.wire 79 79) * a (.virt 15884) := by
  have c48573 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48574 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48575 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_787_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_10
  simp only [← c48573, ← c48574, ← c48575] at e_787_10
  have hr := e_787_10
  linear_combination hr

theorem publicBatchWrapper86_f15394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 47) = a (.wire 79 79) * a (.virt 15885) := by
  have c48576 := (publicBatchWrapper86_copies1518 a h).1
  have c48577 := (publicBatchWrapper86_copies1518 a h).2.1
  have c48578 := (publicBatchWrapper86_copies1518 a h).2.2.1
  have e_787_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_11
  simp only [← c48576, ← c48577, ← c48578] at e_787_11
  have hr := e_787_11
  linear_combination hr

theorem publicBatchWrapper86_f15395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 51) = a (.wire 79 79) * a (.virt 15886) := by
  have c48579 := (publicBatchWrapper86_copies1518 a h).2.2.2.1
  have c48580 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.1
  have c48581 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.1
  have e_787_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_12
  simp only [← c48579, ← c48580, ← c48581] at e_787_12
  have hr := e_787_12
  linear_combination hr

theorem publicBatchWrapper86_f15396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 55) = a (.wire 79 79) * a (.virt 15887) := by
  have c48582 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.1
  have c48583 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.1
  have c48584 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.1
  have e_787_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_13
  simp only [← c48582, ← c48583, ← c48584] at e_787_13
  have hr := e_787_13
  linear_combination hr

theorem publicBatchWrapper86_f15397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 59) = a (.wire 79 79) * a (.virt 15888) := by
  have c48585 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.1
  have c48586 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48587 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_14
  simp only [← c48585, ← c48586, ← c48587] at e_787_14
  have hr := e_787_14
  linear_combination hr

theorem publicBatchWrapper86_f15398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 63) = a (.wire 79 79) * a (.virt 15889) := by
  have c48588 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48589 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48590 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_15
  simp only [← c48588, ← c48589, ← c48590] at e_787_15
  have hr := e_787_15
  linear_combination hr

theorem publicBatchWrapper86_f15399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 67) = a (.wire 79 79) * a (.virt 15890) := by
  have c48591 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48592 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48593 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_16
  simp only [← c48591, ← c48592, ← c48593] at e_787_16
  have hr := e_787_16
  linear_combination hr

theorem publicBatchWrapper86_f15400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 71) = a (.wire 79 79) * a (.virt 15891) := by
  have c48594 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48595 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48596 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_17
  simp only [← c48594, ← c48595, ← c48596] at e_787_17
  have hr := e_787_17
  linear_combination hr

theorem publicBatchWrapper86_f15401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 75) = a (.wire 79 79) * a (.virt 15892) := by
  have c48597 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48598 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48599 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_18
  simp only [← c48597, ← c48598, ← c48599] at e_787_18
  have hr := e_787_18
  linear_combination hr

theorem publicBatchWrapper86_f15402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 79) = a (.wire 79 79) * a (.virt 15893) := by
  have c48600 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48601 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48602 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_19
  simp only [← c48600, ← c48601, ← c48602] at e_787_19
  have hr := e_787_19
  linear_combination hr

theorem publicBatchWrapper86_f15403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 3) = a (.wire 79 79) * a (.virt 15894) := by
  have c48603 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48604 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48605 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_0
  simp only [← c48603, ← c48604, ← c48605] at e_788_0
  have hr := e_788_0
  linear_combination hr

theorem publicBatchWrapper86_f15404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 7) = a (.wire 79 79) * a (.virt 15895) := by
  have c48606 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48607 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48608 := (publicBatchWrapper86_copies1519 a h).1
  have e_788_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_1
  simp only [← c48606, ← c48607, ← c48608] at e_788_1
  have hr := e_788_1
  linear_combination hr

theorem publicBatchWrapper86_f15405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 11) = a (.wire 79 79) * a (.virt 15896) := by
  have c48609 := (publicBatchWrapper86_copies1519 a h).2.1
  have c48610 := (publicBatchWrapper86_copies1519 a h).2.2.1
  have c48611 := (publicBatchWrapper86_copies1519 a h).2.2.2.1
  have e_788_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_2
  simp only [← c48609, ← c48610, ← c48611] at e_788_2
  have hr := e_788_2
  linear_combination hr

theorem publicBatchWrapper86_f15406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 15) = a (.wire 79 79) * a (.virt 15897) := by
  have c48612 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.1
  have c48613 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.1
  have c48614 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.1
  have e_788_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_3
  simp only [← c48612, ← c48613, ← c48614] at e_788_3
  have hr := e_788_3
  linear_combination hr

theorem publicBatchWrapper86_f15407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 19) = a (.wire 79 79) * a (.virt 15898) := by
  have c48615 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.1
  have c48616 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.1
  have c48617 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.1
  have e_788_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_4
  simp only [← c48615, ← c48616, ← c48617] at e_788_4
  have hr := e_788_4
  linear_combination hr

theorem publicBatchWrapper86_f15408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 23) = a (.wire 79 79) * a (.virt 15899) := by
  have c48618 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48619 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48620 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_5
  simp only [← c48618, ← c48619, ← c48620] at e_788_5
  have hr := e_788_5
  linear_combination hr

theorem publicBatchWrapper86_f15409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 27) = a (.wire 79 79) * a (.virt 15900) := by
  have c48621 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48622 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48623 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_6
  simp only [← c48621, ← c48622, ← c48623] at e_788_6
  have hr := e_788_6
  linear_combination hr

theorem publicBatchWrapper86_f15410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 31) = a (.wire 79 79) * a (.virt 15901) := by
  have c48624 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48625 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48626 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_7
  simp only [← c48624, ← c48625, ← c48626] at e_788_7
  have hr := e_788_7
  linear_combination hr

theorem publicBatchWrapper86_f15411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 35) = a (.wire 79 79) * a (.virt 15902) := by
  have c48627 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48628 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48629 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_8
  simp only [← c48627, ← c48628, ← c48629] at e_788_8
  have hr := e_788_8
  linear_combination hr

theorem publicBatchWrapper86_f15412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 39) = a (.wire 79 79) * a (.virt 15903) := by
  have c48630 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48631 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48632 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_9
  simp only [← c48630, ← c48631, ← c48632] at e_788_9
  have hr := e_788_9
  linear_combination hr

theorem publicBatchWrapper86_f15413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 43) = a (.wire 79 79) * a (.virt 15904) := by
  have c48633 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48634 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48635 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_10
  simp only [← c48633, ← c48634, ← c48635] at e_788_10
  have hr := e_788_10
  linear_combination hr

theorem publicBatchWrapper86_f15414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 47) = a (.wire 79 79) * a (.virt 15905) := by
  have c48636 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48637 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48638 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_11
  simp only [← c48636, ← c48637, ← c48638] at e_788_11
  have hr := e_788_11
  linear_combination hr

theorem publicBatchWrapper86_f15415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 51) = a (.wire 79 79) * a (.virt 15906) := by
  have c48639 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48640 := (publicBatchWrapper86_copies1520 a h).1
  have c48641 := (publicBatchWrapper86_copies1520 a h).2.1
  have e_788_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_12
  simp only [← c48639, ← c48640, ← c48641] at e_788_12
  have hr := e_788_12
  linear_combination hr

theorem publicBatchWrapper86_f15416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 55) = a (.wire 79 79) * a (.virt 15907) := by
  have c48642 := (publicBatchWrapper86_copies1520 a h).2.2.1
  have c48643 := (publicBatchWrapper86_copies1520 a h).2.2.2.1
  have c48644 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.1
  have e_788_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_13
  simp only [← c48642, ← c48643, ← c48644] at e_788_13
  have hr := e_788_13
  linear_combination hr

theorem publicBatchWrapper86_f15417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 59) = a (.wire 79 79) * a (.virt 15908) := by
  have c48645 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.1
  have c48646 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.1
  have c48647 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.1
  have e_788_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_14
  simp only [← c48645, ← c48646, ← c48647] at e_788_14
  have hr := e_788_14
  linear_combination hr

theorem publicBatchWrapper86_f15418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 63) = a (.wire 79 79) * a (.virt 15909) := by
  have c48648 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.1
  have c48649 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.1
  have c48650 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_788_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_15
  simp only [← c48648, ← c48649, ← c48650] at e_788_15
  have hr := e_788_15
  linear_combination hr

theorem publicBatchWrapper86_f15419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 67) = a (.wire 79 79) * a (.virt 15910) := by
  have c48651 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48652 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48653 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_16
  simp only [← c48651, ← c48652, ← c48653] at e_788_16
  have hr := e_788_16
  linear_combination hr

theorem publicBatchWrapper86_f15420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 71) = a (.wire 79 79) * a (.virt 15911) := by
  have c48654 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48655 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48656 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_17
  simp only [← c48654, ← c48655, ← c48656] at e_788_17
  have hr := e_788_17
  linear_combination hr

theorem publicBatchWrapper86_f15421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 75) = a (.wire 79 79) * a (.virt 15912) := by
  have c48657 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48658 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48659 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_18
  simp only [← c48657, ← c48658, ← c48659] at e_788_18
  have hr := e_788_18
  linear_combination hr

theorem publicBatchWrapper86_f15422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 79) = a (.wire 79 79) * a (.virt 15913) := by
  have c48660 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48661 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48662 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_19
  simp only [← c48660, ← c48661, ← c48662] at e_788_19
  have hr := e_788_19
  linear_combination hr

theorem publicBatchWrapper86_f15423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 3) = a (.wire 79 79) * a (.virt 15914) := by
  have c48663 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48664 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48665 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_0
  simp only [← c48663, ← c48664, ← c48665] at e_789_0
  have hr := e_789_0
  linear_combination hr

theorem publicBatchWrapper86_f15424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 7) = a (.wire 79 79) * a (.virt 15915) := by
  have c48666 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48667 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48668 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_1
  simp only [← c48666, ← c48667, ← c48668] at e_789_1
  have hr := e_789_1
  linear_combination hr

theorem publicBatchWrapper86_f15425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 11) = a (.wire 79 79) * a (.virt 15916) := by
  have c48669 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48670 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48671 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_789_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_2
  simp only [← c48669, ← c48670, ← c48671] at e_789_2
  have hr := e_789_2
  linear_combination hr

theorem publicBatchWrapper86_f15426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 15) = a (.wire 79 79) * a (.virt 15917) := by
  have c48672 := (publicBatchWrapper86_copies1521 a h).1
  have c48673 := (publicBatchWrapper86_copies1521 a h).2.1
  have c48674 := (publicBatchWrapper86_copies1521 a h).2.2.1
  have e_789_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_3
  simp only [← c48672, ← c48673, ← c48674] at e_789_3
  have hr := e_789_3
  linear_combination hr

theorem publicBatchWrapper86_f15427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 19) = a (.wire 79 79) * a (.virt 15918) := by
  have c48675 := (publicBatchWrapper86_copies1521 a h).2.2.2.1
  have c48676 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.1
  have c48677 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.1
  have e_789_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_4
  simp only [← c48675, ← c48676, ← c48677] at e_789_4
  have hr := e_789_4
  linear_combination hr

theorem publicBatchWrapper86_f15428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 23) = a (.wire 79 79) * a (.virt 15919) := by
  have c48678 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.1
  have c48679 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.1
  have c48680 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.1
  have e_789_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_5
  simp only [← c48678, ← c48679, ← c48680] at e_789_5
  have hr := e_789_5
  linear_combination hr

theorem publicBatchWrapper86_f15429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 27) = a (.wire 79 79) * a (.virt 15920) := by
  have c48681 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.1
  have c48682 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48683 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_6
  simp only [← c48681, ← c48682, ← c48683] at e_789_6
  have hr := e_789_6
  linear_combination hr

theorem publicBatchWrapper86_f15430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 31) = a (.wire 79 79) * a (.virt 15921) := by
  have c48684 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48685 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48686 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_7
  simp only [← c48684, ← c48685, ← c48686] at e_789_7
  have hr := e_789_7
  linear_combination hr

theorem publicBatchWrapper86_f15431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 35) = a (.wire 79 79) * a (.virt 15922) := by
  have c48687 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48688 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48689 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_8
  simp only [← c48687, ← c48688, ← c48689] at e_789_8
  have hr := e_789_8
  linear_combination hr

theorem publicBatchWrapper86_f15432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 39) = a (.wire 79 79) * a (.virt 15923) := by
  have c48690 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48691 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48692 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_9
  simp only [← c48690, ← c48691, ← c48692] at e_789_9
  have hr := e_789_9
  linear_combination hr

theorem publicBatchWrapper86_f15433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 43) = a (.wire 79 79) * a (.virt 15924) := by
  have c48693 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48694 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48695 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_10
  simp only [← c48693, ← c48694, ← c48695] at e_789_10
  have hr := e_789_10
  linear_combination hr

theorem publicBatchWrapper86_f15434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 47) = a (.wire 79 79) * a (.virt 15925) := by
  have c48696 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48697 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48698 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_11
  simp only [← c48696, ← c48697, ← c48698] at e_789_11
  have hr := e_789_11
  linear_combination hr

theorem publicBatchWrapper86_f15435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 51) = a (.wire 79 79) * a (.virt 15926) := by
  have c48699 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48700 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48701 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_12
  simp only [← c48699, ← c48700, ← c48701] at e_789_12
  have hr := e_789_12
  linear_combination hr

theorem publicBatchWrapper86_f15436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 55) = a (.wire 79 79) * a (.virt 15927) := by
  have c48702 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48703 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48704 := (publicBatchWrapper86_copies1522 a h).1
  have e_789_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_13
  simp only [← c48702, ← c48703, ← c48704] at e_789_13
  have hr := e_789_13
  linear_combination hr

theorem publicBatchWrapper86_f15437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 59) = a (.wire 79 79) * a (.virt 15928) := by
  have c48705 := (publicBatchWrapper86_copies1522 a h).2.1
  have c48706 := (publicBatchWrapper86_copies1522 a h).2.2.1
  have c48707 := (publicBatchWrapper86_copies1522 a h).2.2.2.1
  have e_789_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_14
  simp only [← c48705, ← c48706, ← c48707] at e_789_14
  have hr := e_789_14
  linear_combination hr

theorem publicBatchWrapper86_f15438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 63) = a (.wire 79 79) * a (.virt 15929) := by
  have c48708 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.1
  have c48709 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.1
  have c48710 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.1
  have e_789_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_15
  simp only [← c48708, ← c48709, ← c48710] at e_789_15
  have hr := e_789_15
  linear_combination hr

theorem publicBatchWrapper86_f15439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 67) = a (.wire 79 79) * a (.virt 15930) := by
  have c48711 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.1
  have c48712 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.1
  have c48713 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.1
  have e_789_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_16
  simp only [← c48711, ← c48712, ← c48713] at e_789_16
  have hr := e_789_16
  linear_combination hr

theorem publicBatchWrapper86_f15440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 71) = a (.wire 79 79) * a (.virt 15931) := by
  have c48714 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48715 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48716 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_17
  simp only [← c48714, ← c48715, ← c48716] at e_789_17
  have hr := e_789_17
  linear_combination hr

theorem publicBatchWrapper86_f15441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 75) = a (.wire 79 79) * a (.virt 15932) := by
  have c48717 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48718 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48719 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_18
  simp only [← c48717, ← c48718, ← c48719] at e_789_18
  have hr := e_789_18
  linear_combination hr

theorem publicBatchWrapper86_f15442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 79) = a (.wire 79 79) * a (.virt 15933) := by
  have c48720 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48721 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48722 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_19
  simp only [← c48720, ← c48721, ← c48722] at e_789_19
  have hr := e_789_19
  linear_combination hr

theorem publicBatchWrapper86_f15443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 3) = a (.wire 79 79) * a (.virt 15934) := by
  have c48723 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48724 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48725 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_0
  simp only [← c48723, ← c48724, ← c48725] at e_790_0
  have hr := e_790_0
  linear_combination hr

theorem publicBatchWrapper86_f15444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 7) = a (.wire 79 79) * a (.virt 15935) := by
  have c48726 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48727 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48728 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_1
  simp only [← c48726, ← c48727, ← c48728] at e_790_1
  have hr := e_790_1
  linear_combination hr

theorem publicBatchWrapper86_f15445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 11) = a (.wire 79 79) * a (.virt 15936) := by
  have c48729 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48730 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48731 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_2
  simp only [← c48729, ← c48730, ← c48731] at e_790_2
  have hr := e_790_2
  linear_combination hr

theorem publicBatchWrapper86_f15446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 15) = a (.wire 79 79) * a (.virt 15937) := by
  have c48732 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48733 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48734 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_3
  simp only [← c48732, ← c48733, ← c48734] at e_790_3
  have hr := e_790_3
  linear_combination hr

theorem publicBatchWrapper86_f15447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 19) = a (.wire 79 79) * a (.virt 15938) := by
  have c48735 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48736 := (publicBatchWrapper86_copies1523 a h).1
  have c48737 := (publicBatchWrapper86_copies1523 a h).2.1
  have e_790_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_4
  simp only [← c48735, ← c48736, ← c48737] at e_790_4
  have hr := e_790_4
  linear_combination hr

theorem publicBatchWrapper86_f15448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 23) = a (.wire 79 79) * a (.virt 15939) := by
  have c48738 := (publicBatchWrapper86_copies1523 a h).2.2.1
  have c48739 := (publicBatchWrapper86_copies1523 a h).2.2.2.1
  have c48740 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.1
  have e_790_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_5
  simp only [← c48738, ← c48739, ← c48740] at e_790_5
  have hr := e_790_5
  linear_combination hr

theorem publicBatchWrapper86_f15449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 27) = a (.wire 79 79) * a (.virt 15940) := by
  have c48741 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.1
  have c48742 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.1
  have c48743 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.1
  have e_790_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_6
  simp only [← c48741, ← c48742, ← c48743] at e_790_6
  have hr := e_790_6
  linear_combination hr

theorem publicBatchWrapper86_f15450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 31) = a (.wire 79 79) * a (.virt 15941) := by
  have c48744 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.1
  have c48745 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.1
  have c48746 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_790_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_7
  simp only [← c48744, ← c48745, ← c48746] at e_790_7
  have hr := e_790_7
  linear_combination hr

theorem publicBatchWrapper86_f15451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 35) = a (.wire 79 79) * a (.virt 15942) := by
  have c48747 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48748 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48749 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_8
  simp only [← c48747, ← c48748, ← c48749] at e_790_8
  have hr := e_790_8
  linear_combination hr

theorem publicBatchWrapper86_f15452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 39) = a (.wire 79 79) * a (.virt 15943) := by
  have c48750 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48751 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48752 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_9
  simp only [← c48750, ← c48751, ← c48752] at e_790_9
  have hr := e_790_9
  linear_combination hr

theorem publicBatchWrapper86_f15453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 43) = a (.wire 79 79) * a (.virt 15944) := by
  have c48753 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48754 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48755 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_10
  simp only [← c48753, ← c48754, ← c48755] at e_790_10
  have hr := e_790_10
  linear_combination hr

theorem publicBatchWrapper86_f15454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 47) = a (.wire 79 79) * a (.virt 15945) := by
  have c48756 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48757 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48758 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_11
  simp only [← c48756, ← c48757, ← c48758] at e_790_11
  have hr := e_790_11
  linear_combination hr

theorem publicBatchWrapper86_f15455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 51) = a (.wire 79 79) * a (.virt 15946) := by
  have c48759 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48760 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48761 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_12
  simp only [← c48759, ← c48760, ← c48761] at e_790_12
  have hr := e_790_12
  linear_combination hr

theorem publicBatchWrapper86_f15456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 55) = a (.wire 79 79) * a (.virt 15947) := by
  have c48762 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48763 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48764 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_13
  simp only [← c48762, ← c48763, ← c48764] at e_790_13
  have hr := e_790_13
  linear_combination hr

theorem publicBatchWrapper86_f15457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 59) = a (.wire 79 79) * a (.virt 15948) := by
  have c48765 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48766 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48767 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_790_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_14
  simp only [← c48765, ← c48766, ← c48767] at e_790_14
  have hr := e_790_14
  linear_combination hr

theorem publicBatchWrapper86_f15458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 63) = a (.wire 79 79) * a (.virt 15949) := by
  have c48768 := (publicBatchWrapper86_copies1524 a h).1
  have c48769 := (publicBatchWrapper86_copies1524 a h).2.1
  have c48770 := (publicBatchWrapper86_copies1524 a h).2.2.1
  have e_790_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_15
  simp only [← c48768, ← c48769, ← c48770] at e_790_15
  have hr := e_790_15
  linear_combination hr

theorem publicBatchWrapper86_f15459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 67) = a (.wire 79 79) * a (.virt 15950) := by
  have c48771 := (publicBatchWrapper86_copies1524 a h).2.2.2.1
  have c48772 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.1
  have c48773 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.1
  have e_790_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_16
  simp only [← c48771, ← c48772, ← c48773] at e_790_16
  have hr := e_790_16
  linear_combination hr

theorem publicBatchWrapper86_f15460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 71) = a (.wire 79 79) * a (.virt 15951) := by
  have c48774 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.1
  have c48775 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.1
  have c48776 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.1
  have e_790_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_17
  simp only [← c48774, ← c48775, ← c48776] at e_790_17
  have hr := e_790_17
  linear_combination hr

theorem publicBatchWrapper86_f15461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 75) = a (.wire 79 79) * a (.virt 15952) := by
  have c48777 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.1
  have c48778 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48779 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_18
  simp only [← c48777, ← c48778, ← c48779] at e_790_18
  have hr := e_790_18
  linear_combination hr

theorem publicBatchWrapper86_f15462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 79) = a (.wire 79 79) * a (.virt 15953) := by
  have c48780 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48781 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48782 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_19
  simp only [← c48780, ← c48781, ← c48782] at e_790_19
  have hr := e_790_19
  linear_combination hr

theorem publicBatchWrapper86_f15463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 3) = a (.wire 79 79) * a (.virt 15954) := by
  have c48783 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48784 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48785 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_0
  simp only [← c48783, ← c48784, ← c48785] at e_791_0
  have hr := e_791_0
  linear_combination hr

theorem publicBatchWrapper86_f15464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 7) = a (.wire 79 79) * a (.virt 15955) := by
  have c48786 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48787 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48788 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_1
  simp only [← c48786, ← c48787, ← c48788] at e_791_1
  have hr := e_791_1
  linear_combination hr

theorem publicBatchWrapper86_f15465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 11) = a (.wire 79 79) * a (.virt 15956) := by
  have c48789 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48790 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48791 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_2
  simp only [← c48789, ← c48790, ← c48791] at e_791_2
  have hr := e_791_2
  linear_combination hr

theorem publicBatchWrapper86_f15466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 15) = a (.wire 79 79) * a (.virt 15957) := by
  have c48792 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48793 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48794 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_3
  simp only [← c48792, ← c48793, ← c48794] at e_791_3
  have hr := e_791_3
  linear_combination hr

theorem publicBatchWrapper86_f15467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 19) = a (.wire 79 79) * a (.virt 15958) := by
  have c48795 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48796 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48797 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_4
  simp only [← c48795, ← c48796, ← c48797] at e_791_4
  have hr := e_791_4
  linear_combination hr

theorem publicBatchWrapper86_f15468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 23) = a (.wire 79 79) * a (.virt 15959) := by
  have c48798 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48799 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48800 := (publicBatchWrapper86_copies1525 a h).1
  have e_791_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_5
  simp only [← c48798, ← c48799, ← c48800] at e_791_5
  have hr := e_791_5
  linear_combination hr

theorem publicBatchWrapper86_f15469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 27) = a (.wire 79 79) * a (.virt 15960) := by
  have c48801 := (publicBatchWrapper86_copies1525 a h).2.1
  have c48802 := (publicBatchWrapper86_copies1525 a h).2.2.1
  have c48803 := (publicBatchWrapper86_copies1525 a h).2.2.2.1
  have e_791_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_6
  simp only [← c48801, ← c48802, ← c48803] at e_791_6
  have hr := e_791_6
  linear_combination hr

theorem publicBatchWrapper86_f15470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 31) = a (.wire 79 79) * a (.virt 15961) := by
  have c48804 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.1
  have c48805 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.1
  have c48806 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.1
  have e_791_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_7
  simp only [← c48804, ← c48805, ← c48806] at e_791_7
  have hr := e_791_7
  linear_combination hr

theorem publicBatchWrapper86_f15471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 35) = a (.wire 79 79) * a (.virt 15962) := by
  have c48807 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.1
  have c48808 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.1
  have c48809 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.1
  have e_791_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_8
  simp only [← c48807, ← c48808, ← c48809] at e_791_8
  have hr := e_791_8
  linear_combination hr

theorem publicBatchWrapper86_f15472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 39) = a (.wire 79 79) * a (.virt 15963) := by
  have c48810 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48811 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48812 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_9
  simp only [← c48810, ← c48811, ← c48812] at e_791_9
  have hr := e_791_9
  linear_combination hr

theorem publicBatchWrapper86_f15473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 43) = a (.wire 79 79) * a (.virt 15964) := by
  have c48813 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48814 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48815 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_10
  simp only [← c48813, ← c48814, ← c48815] at e_791_10
  have hr := e_791_10
  linear_combination hr

theorem publicBatchWrapper86_f15474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 47) = a (.wire 79 79) * a (.virt 15965) := by
  have c48816 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48817 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48818 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_11
  simp only [← c48816, ← c48817, ← c48818] at e_791_11
  have hr := e_791_11
  linear_combination hr

theorem publicBatchWrapper86_f15475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 51) = a (.wire 79 79) * a (.virt 15966) := by
  have c48819 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48820 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48821 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_12
  simp only [← c48819, ← c48820, ← c48821] at e_791_12
  have hr := e_791_12
  linear_combination hr

theorem publicBatchWrapper86_f15476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 55) = a (.wire 79 79) * a (.virt 15967) := by
  have c48822 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48823 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48824 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_13
  simp only [← c48822, ← c48823, ← c48824] at e_791_13
  have hr := e_791_13
  linear_combination hr

theorem publicBatchWrapper86_f15477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 59) = a (.wire 79 79) * a (.virt 15968) := by
  have c48825 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48826 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48827 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_14
  simp only [← c48825, ← c48826, ← c48827] at e_791_14
  have hr := e_791_14
  linear_combination hr

theorem publicBatchWrapper86_f15478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 63) = a (.wire 79 79) * a (.virt 15969) := by
  have c48828 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48829 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48830 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_15
  simp only [← c48828, ← c48829, ← c48830] at e_791_15
  have hr := e_791_15
  linear_combination hr

theorem publicBatchWrapper86_f15479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 67) = a (.wire 81 35) * a (.virt 16010) := by
  have c48831 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48832 := (publicBatchWrapper86_copies1526 a h).1
  have c48833 := (publicBatchWrapper86_copies1526 a h).2.1
  have e_791_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_16
  simp only [← c48831, ← c48832, ← c48833] at e_791_16
  have hr := e_791_16
  linear_combination hr

theorem publicBatchWrapper86_f15480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 71) = a (.wire 81 35) * a (.virt 16011) := by
  have c48834 := (publicBatchWrapper86_copies1526 a h).2.2.1
  have c48835 := (publicBatchWrapper86_copies1526 a h).2.2.2.1
  have c48836 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.1
  have e_791_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_17
  simp only [← c48834, ← c48835, ← c48836] at e_791_17
  have hr := e_791_17
  linear_combination hr

theorem publicBatchWrapper86_f15481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 75) = a (.wire 81 35) * a (.virt 16012) := by
  have c48837 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.1
  have c48838 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.1
  have c48839 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.1
  have e_791_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_18
  simp only [← c48837, ← c48838, ← c48839] at e_791_18
  have hr := e_791_18
  linear_combination hr

theorem publicBatchWrapper86_f15482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 79) = a (.wire 81 35) * a (.virt 16013) := by
  have c48840 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.1
  have c48841 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.1
  have c48842 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_791_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_19
  simp only [← c48840, ← c48841, ← c48842] at e_791_19
  have hr := e_791_19
  linear_combination hr

theorem publicBatchWrapper86_f15483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 3) = a (.wire 81 35) * a (.virt 16014) := by
  have c48843 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48844 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48845 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_0
  simp only [← c48843, ← c48844, ← c48845] at e_792_0
  have hr := e_792_0
  linear_combination hr

theorem publicBatchWrapper86_f15484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 7) = a (.wire 81 35) * a (.virt 16015) := by
  have c48846 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48847 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48848 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_1
  simp only [← c48846, ← c48847, ← c48848] at e_792_1
  have hr := e_792_1
  linear_combination hr

theorem publicBatchWrapper86_f15485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 11) = a (.wire 81 35) * a (.virt 16016) := by
  have c48849 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48850 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48851 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_2
  simp only [← c48849, ← c48850, ← c48851] at e_792_2
  have hr := e_792_2
  linear_combination hr

theorem publicBatchWrapper86_f15486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 15) = a (.wire 81 35) * a (.virt 16017) := by
  have c48852 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48853 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48854 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_3
  simp only [← c48852, ← c48853, ← c48854] at e_792_3
  have hr := e_792_3
  linear_combination hr

theorem publicBatchWrapper86_f15487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 19) = a (.wire 81 35) * a (.virt 16018) := by
  have c48855 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48856 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48857 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_4
  simp only [← c48855, ← c48856, ← c48857] at e_792_4
  have hr := e_792_4
  linear_combination hr

theorem publicBatchWrapper86_f15488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 23) = a (.wire 81 35) * a (.virt 16019) := by
  have c48858 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48859 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48860 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_5
  simp only [← c48858, ← c48859, ← c48860] at e_792_5
  have hr := e_792_5
  linear_combination hr

theorem publicBatchWrapper86_f15489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 27) = a (.wire 81 35) * a (.virt 16020) := by
  have c48861 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48862 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48863 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_792_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_6
  simp only [← c48861, ← c48862, ← c48863] at e_792_6
  have hr := e_792_6
  linear_combination hr

theorem publicBatchWrapper86_f15490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 31) = a (.wire 81 35) * a (.virt 16021) := by
  have c48864 := (publicBatchWrapper86_copies1527 a h).1
  have c48865 := (publicBatchWrapper86_copies1527 a h).2.1
  have c48866 := (publicBatchWrapper86_copies1527 a h).2.2.1
  have e_792_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_7
  simp only [← c48864, ← c48865, ← c48866] at e_792_7
  have hr := e_792_7
  linear_combination hr

theorem publicBatchWrapper86_f15491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 35) = a (.wire 81 35) * a (.virt 16022) := by
  have c48867 := (publicBatchWrapper86_copies1527 a h).2.2.2.1
  have c48868 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.1
  have c48869 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.1
  have e_792_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_8
  simp only [← c48867, ← c48868, ← c48869] at e_792_8
  have hr := e_792_8
  linear_combination hr

theorem publicBatchWrapper86_f15492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 39) = a (.wire 81 35) * a (.virt 16023) := by
  have c48870 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.1
  have c48871 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.1
  have c48872 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.1
  have e_792_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_9
  simp only [← c48870, ← c48871, ← c48872] at e_792_9
  have hr := e_792_9
  linear_combination hr

theorem publicBatchWrapper86_f15493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 43) = a (.wire 81 35) * a (.virt 16024) := by
  have c48873 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.1
  have c48874 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48875 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_10
  simp only [← c48873, ← c48874, ← c48875] at e_792_10
  have hr := e_792_10
  linear_combination hr

theorem publicBatchWrapper86_f15494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 47) = a (.wire 81 35) * a (.virt 16025) := by
  have c48876 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48877 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48878 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_11
  simp only [← c48876, ← c48877, ← c48878] at e_792_11
  have hr := e_792_11
  linear_combination hr

theorem publicBatchWrapper86_f15495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 51) = a (.wire 81 35) * a (.virt 16026) := by
  have c48879 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48880 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48881 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_12
  simp only [← c48879, ← c48880, ← c48881] at e_792_12
  have hr := e_792_12
  linear_combination hr

theorem publicBatchWrapper86_f15496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 55) = a (.wire 81 35) * a (.virt 16027) := by
  have c48882 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48883 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48884 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_13
  simp only [← c48882, ← c48883, ← c48884] at e_792_13
  have hr := e_792_13
  linear_combination hr

theorem publicBatchWrapper86_f15497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 59) = a (.wire 81 35) * a (.virt 16028) := by
  have c48885 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48886 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48887 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_14
  simp only [← c48885, ← c48886, ← c48887] at e_792_14
  have hr := e_792_14
  linear_combination hr

theorem publicBatchWrapper86_f15498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 63) = a (.wire 81 35) * a (.virt 16029) := by
  have c48888 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48889 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48890 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_15
  simp only [← c48888, ← c48889, ← c48890] at e_792_15
  have hr := e_792_15
  linear_combination hr

theorem publicBatchWrapper86_f15499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 67) = a (.wire 81 35) * a (.virt 16030) := by
  have c48891 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48892 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48893 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_16
  simp only [← c48891, ← c48892, ← c48893] at e_792_16
  have hr := e_792_16
  linear_combination hr

theorem publicBatchWrapper86_f15500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 71) = a (.wire 81 35) * a (.virt 16031) := by
  have c48894 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48895 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48896 := (publicBatchWrapper86_copies1528 a h).1
  have e_792_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_17
  simp only [← c48894, ← c48895, ← c48896] at e_792_17
  have hr := e_792_17
  linear_combination hr

theorem publicBatchWrapper86_f15501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 75) = a (.wire 81 35) * a (.virt 16032) := by
  have c48897 := (publicBatchWrapper86_copies1528 a h).2.1
  have c48898 := (publicBatchWrapper86_copies1528 a h).2.2.1
  have c48899 := (publicBatchWrapper86_copies1528 a h).2.2.2.1
  have e_792_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_18
  simp only [← c48897, ← c48898, ← c48899] at e_792_18
  have hr := e_792_18
  linear_combination hr

theorem publicBatchWrapper86_f15502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 79) = a (.wire 81 35) * a (.virt 16033) := by
  have c48900 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.1
  have c48901 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.1
  have c48902 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.1
  have e_792_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_19
  simp only [← c48900, ← c48901, ← c48902] at e_792_19
  have hr := e_792_19
  linear_combination hr

theorem publicBatchWrapper86_f15503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 3) = a (.wire 81 35) * a (.virt 16034) := by
  have c48903 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.1
  have c48904 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.1
  have c48905 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.1
  have e_793_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_0
  simp only [← c48903, ← c48904, ← c48905] at e_793_0
  have hr := e_793_0
  linear_combination hr

theorem publicBatchWrapper86_f15504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 7) = a (.wire 81 35) * a (.virt 16035) := by
  have c48906 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48907 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48908 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_1
  simp only [← c48906, ← c48907, ← c48908] at e_793_1
  have hr := e_793_1
  linear_combination hr

theorem publicBatchWrapper86_f15505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 11) = a (.wire 81 35) * a (.virt 16036) := by
  have c48909 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48910 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48911 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_2
  simp only [← c48909, ← c48910, ← c48911] at e_793_2
  have hr := e_793_2
  linear_combination hr

theorem publicBatchWrapper86_f15506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 15) = a (.wire 81 35) * a (.virt 16037) := by
  have c48912 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48913 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48914 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_3
  simp only [← c48912, ← c48913, ← c48914] at e_793_3
  have hr := e_793_3
  linear_combination hr

theorem publicBatchWrapper86_f15507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 19) = a (.wire 81 35) * a (.virt 16038) := by
  have c48915 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48916 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48917 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_4
  simp only [← c48915, ← c48916, ← c48917] at e_793_4
  have hr := e_793_4
  linear_combination hr

theorem publicBatchWrapper86_f15508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 23) = a (.wire 81 35) * a (.virt 16039) := by
  have c48918 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48919 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48920 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_5
  simp only [← c48918, ← c48919, ← c48920] at e_793_5
  have hr := e_793_5
  linear_combination hr

theorem publicBatchWrapper86_f15509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 27) = a (.wire 81 35) * a (.virt 16040) := by
  have c48921 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48922 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48923 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_6
  simp only [← c48921, ← c48922, ← c48923] at e_793_6
  have hr := e_793_6
  linear_combination hr

theorem publicBatchWrapper86_f15510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 31) = a (.wire 81 35) * a (.virt 16041) := by
  have c48924 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48925 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48926 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_7
  simp only [← c48924, ← c48925, ← c48926] at e_793_7
  have hr := e_793_7
  linear_combination hr

theorem publicBatchWrapper86_f15511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 35) = a (.wire 81 35) * a (.virt 16042) := by
  have c48927 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48928 := (publicBatchWrapper86_copies1529 a h).1
  have c48929 := (publicBatchWrapper86_copies1529 a h).2.1
  have e_793_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_8
  simp only [← c48927, ← c48928, ← c48929] at e_793_8
  have hr := e_793_8
  linear_combination hr

theorem publicBatchWrapper86_f15512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 39) = a (.wire 81 35) * a (.virt 16043) := by
  have c48930 := (publicBatchWrapper86_copies1529 a h).2.2.1
  have c48931 := (publicBatchWrapper86_copies1529 a h).2.2.2.1
  have c48932 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.1
  have e_793_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_9
  simp only [← c48930, ← c48931, ← c48932] at e_793_9
  have hr := e_793_9
  linear_combination hr

theorem publicBatchWrapper86_f15513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 43) = a (.wire 81 35) * a (.virt 16044) := by
  have c48933 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.1
  have c48934 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.1
  have c48935 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.1
  have e_793_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_10
  simp only [← c48933, ← c48934, ← c48935] at e_793_10
  have hr := e_793_10
  linear_combination hr

theorem publicBatchWrapper86_f15514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 47) = a (.wire 81 35) * a (.virt 16045) := by
  have c48936 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.1
  have c48937 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.1
  have c48938 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_793_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_11
  simp only [← c48936, ← c48937, ← c48938] at e_793_11
  have hr := e_793_11
  linear_combination hr

theorem publicBatchWrapper86_f15515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 51) = a (.wire 81 35) * a (.virt 16046) := by
  have c48939 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48940 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48941 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_12
  simp only [← c48939, ← c48940, ← c48941] at e_793_12
  have hr := e_793_12
  linear_combination hr

theorem publicBatchWrapper86_f15516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 55) = a (.wire 81 35) * a (.virt 16047) := by
  have c48942 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48943 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48944 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_13
  simp only [← c48942, ← c48943, ← c48944] at e_793_13
  have hr := e_793_13
  linear_combination hr

theorem publicBatchWrapper86_f15517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 59) = a (.wire 81 35) * a (.virt 16048) := by
  have c48945 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48946 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48947 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_14
  simp only [← c48945, ← c48946, ← c48947] at e_793_14
  have hr := e_793_14
  linear_combination hr

theorem publicBatchWrapper86_f15518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 63) = a (.wire 81 35) * a (.virt 16049) := by
  have c48948 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48949 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48950 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_15
  simp only [← c48948, ← c48949, ← c48950] at e_793_15
  have hr := e_793_15
  linear_combination hr

theorem publicBatchWrapper86_f15519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 67) = a (.wire 81 35) * a (.virt 16050) := by
  have c48951 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48952 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48953 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_16
  simp only [← c48951, ← c48952, ← c48953] at e_793_16
  have hr := e_793_16
  linear_combination hr

theorem publicBatchWrapper86_f15520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 71) = a (.wire 81 35) * a (.virt 16051) := by
  have c48954 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48955 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48956 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_17
  simp only [← c48954, ← c48955, ← c48956] at e_793_17
  have hr := e_793_17
  linear_combination hr

theorem publicBatchWrapper86_f15521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 75) = a (.wire 81 35) * a (.virt 16052) := by
  have c48957 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48958 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48959 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_793_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_18
  simp only [← c48957, ← c48958, ← c48959] at e_793_18
  have hr := e_793_18
  linear_combination hr

theorem publicBatchWrapper86_f15522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 79) = a (.wire 81 35) * a (.virt 16053) := by
  have c48960 := (publicBatchWrapper86_copies1530 a h).1
  have c48961 := (publicBatchWrapper86_copies1530 a h).2.1
  have c48962 := (publicBatchWrapper86_copies1530 a h).2.2.1
  have e_793_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_19
  simp only [← c48960, ← c48961, ← c48962] at e_793_19
  have hr := e_793_19
  linear_combination hr

theorem publicBatchWrapper86_f15523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 3) = a (.wire 81 35) * a (.virt 16054) := by
  have c48963 := (publicBatchWrapper86_copies1530 a h).2.2.2.1
  have c48964 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.1
  have c48965 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.1
  have e_794_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_0
  simp only [← c48963, ← c48964, ← c48965] at e_794_0
  have hr := e_794_0
  linear_combination hr

theorem publicBatchWrapper86_f15524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 7) = a (.wire 81 35) * a (.virt 16055) := by
  have c48966 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.1
  have c48967 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.1
  have c48968 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.1
  have e_794_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_1
  simp only [← c48966, ← c48967, ← c48968] at e_794_1
  have hr := e_794_1
  linear_combination hr

theorem publicBatchWrapper86_f15525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 11) = a (.wire 81 35) * a (.virt 16056) := by
  have c48969 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.1
  have c48970 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48971 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_2
  simp only [← c48969, ← c48970, ← c48971] at e_794_2
  have hr := e_794_2
  linear_combination hr

theorem publicBatchWrapper86_f15526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 15) = a (.wire 81 35) * a (.virt 16057) := by
  have c48972 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48973 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48974 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_3
  simp only [← c48972, ← c48973, ← c48974] at e_794_3
  have hr := e_794_3
  linear_combination hr

theorem publicBatchWrapper86_f15527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 19) = a (.wire 81 35) * a (.virt 16058) := by
  have c48975 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48976 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48977 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_4
  simp only [← c48975, ← c48976, ← c48977] at e_794_4
  have hr := e_794_4
  linear_combination hr

theorem publicBatchWrapper86_f15528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 23) = a (.wire 81 35) * a (.virt 16059) := by
  have c48978 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48979 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48980 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_5
  simp only [← c48978, ← c48979, ← c48980] at e_794_5
  have hr := e_794_5
  linear_combination hr

theorem publicBatchWrapper86_f15529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 27) = a (.wire 81 35) * a (.virt 16060) := by
  have c48981 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48982 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48983 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_6
  simp only [← c48981, ← c48982, ← c48983] at e_794_6
  have hr := e_794_6
  linear_combination hr

theorem publicBatchWrapper86_f15530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 31) = a (.wire 81 35) * a (.virt 16061) := by
  have c48984 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48985 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48986 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_7
  simp only [← c48984, ← c48985, ← c48986] at e_794_7
  have hr := e_794_7
  linear_combination hr

theorem publicBatchWrapper86_f15531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 35) = a (.wire 81 35) * a (.virt 16062) := by
  have c48987 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48988 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48989 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_8
  simp only [← c48987, ← c48988, ← c48989] at e_794_8
  have hr := e_794_8
  linear_combination hr

theorem publicBatchWrapper86_f15532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 39) = a (.wire 81 35) * a (.virt 16063) := by
  have c48990 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48991 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48992 := (publicBatchWrapper86_copies1531 a h).1
  have e_794_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_9
  simp only [← c48990, ← c48991, ← c48992] at e_794_9
  have hr := e_794_9
  linear_combination hr

theorem publicBatchWrapper86_f15533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 43) = a (.wire 81 35) * a (.virt 16064) := by
  have c48993 := (publicBatchWrapper86_copies1531 a h).2.1
  have c48994 := (publicBatchWrapper86_copies1531 a h).2.2.1
  have c48995 := (publicBatchWrapper86_copies1531 a h).2.2.2.1
  have e_794_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_10
  simp only [← c48993, ← c48994, ← c48995] at e_794_10
  have hr := e_794_10
  linear_combination hr

theorem publicBatchWrapper86_f15534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 47) = a (.wire 81 35) * a (.virt 16065) := by
  have c48996 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.1
  have c48997 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.1
  have c48998 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.1
  have e_794_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_11
  simp only [← c48996, ← c48997, ← c48998] at e_794_11
  have hr := e_794_11
  linear_combination hr

theorem publicBatchWrapper86_f15535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 51) = a (.wire 81 35) * a (.virt 16066) := by
  have c48999 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.1
  have c49000 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.1
  have c49001 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.1
  have e_794_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_12
  simp only [← c48999, ← c49000, ← c49001] at e_794_12
  have hr := e_794_12
  linear_combination hr

theorem publicBatchWrapper86_f15536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 55) = a (.wire 81 35) * a (.virt 16067) := by
  have c49002 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49003 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49004 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_13
  simp only [← c49002, ← c49003, ← c49004] at e_794_13
  have hr := e_794_13
  linear_combination hr

theorem publicBatchWrapper86_f15537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 59) = a (.wire 81 35) * a (.virt 16068) := by
  have c49005 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49006 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49007 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_14
  simp only [← c49005, ← c49006, ← c49007] at e_794_14
  have hr := e_794_14
  linear_combination hr

theorem publicBatchWrapper86_f15538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 63) = a (.wire 81 35) * a (.virt 16069) := by
  have c49008 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49009 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49010 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_15
  simp only [← c49008, ← c49009, ← c49010] at e_794_15
  have hr := e_794_15
  linear_combination hr

theorem publicBatchWrapper86_f15539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 67) = a (.wire 81 35) * a (.virt 16070) := by
  have c49011 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49012 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49013 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_16
  simp only [← c49011, ← c49012, ← c49013] at e_794_16
  have hr := e_794_16
  linear_combination hr

theorem publicBatchWrapper86_f15540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 71) = a (.wire 81 35) * a (.virt 16071) := by
  have c49014 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49015 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49016 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_17
  simp only [← c49014, ← c49015, ← c49016] at e_794_17
  have hr := e_794_17
  linear_combination hr

theorem publicBatchWrapper86_f15541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 75) = a (.wire 81 35) * a (.virt 16072) := by
  have c49017 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49018 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49019 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_18
  simp only [← c49017, ← c49018, ← c49019] at e_794_18
  have hr := e_794_18
  linear_combination hr

theorem publicBatchWrapper86_f15542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 79) = a (.wire 81 35) * a (.virt 16073) := by
  have c49020 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49021 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49022 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_19
  simp only [← c49020, ← c49021, ← c49022] at e_794_19
  have hr := e_794_19
  linear_combination hr

theorem publicBatchWrapper86_f15543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 3) = a (.wire 81 35) * a (.virt 16074) := by
  have c49023 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49024 := (publicBatchWrapper86_copies1532 a h).1
  have c49025 := (publicBatchWrapper86_copies1532 a h).2.1
  have e_795_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_0
  simp only [← c49023, ← c49024, ← c49025] at e_795_0
  have hr := e_795_0
  linear_combination hr

theorem publicBatchWrapper86_f15544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 7) = a (.wire 81 35) * a (.virt 16075) := by
  have c49026 := (publicBatchWrapper86_copies1532 a h).2.2.1
  have c49027 := (publicBatchWrapper86_copies1532 a h).2.2.2.1
  have c49028 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.1
  have e_795_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_1
  simp only [← c49026, ← c49027, ← c49028] at e_795_1
  have hr := e_795_1
  linear_combination hr

theorem publicBatchWrapper86_f15545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 11) = a (.wire 81 35) * a (.virt 16076) := by
  have c49029 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.1
  have c49030 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.1
  have c49031 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.1
  have e_795_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_2
  simp only [← c49029, ← c49030, ← c49031] at e_795_2
  have hr := e_795_2
  linear_combination hr

theorem publicBatchWrapper86_f15546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 15) = a (.wire 81 35) * a (.virt 16077) := by
  have c49032 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.1
  have c49033 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.1
  have c49034 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_795_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_3
  simp only [← c49032, ← c49033, ← c49034] at e_795_3
  have hr := e_795_3
  linear_combination hr

theorem publicBatchWrapper86_f15547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 19) = a (.wire 81 35) * a (.virt 16078) := by
  have c49035 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49036 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49037 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_4
  simp only [← c49035, ← c49036, ← c49037] at e_795_4
  have hr := e_795_4
  linear_combination hr

theorem publicBatchWrapper86_f15548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 23) = a (.wire 81 35) * a (.virt 16079) := by
  have c49038 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49039 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49040 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_5
  simp only [← c49038, ← c49039, ← c49040] at e_795_5
  have hr := e_795_5
  linear_combination hr

theorem publicBatchWrapper86_f15549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 27) = a (.wire 81 35) * a (.virt 16080) := by
  have c49041 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49042 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49043 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_6
  simp only [← c49041, ← c49042, ← c49043] at e_795_6
  have hr := e_795_6
  linear_combination hr

theorem publicBatchWrapper86_f15550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 31) = a (.wire 81 35) * a (.virt 16081) := by
  have c49044 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49045 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49046 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_7
  simp only [← c49044, ← c49045, ← c49046] at e_795_7
  have hr := e_795_7
  linear_combination hr

theorem publicBatchWrapper86_f15551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 35) = a (.wire 81 35) * a (.virt 16082) := by
  have c49047 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49048 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49049 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_8
  simp only [← c49047, ← c49048, ← c49049] at e_795_8
  have hr := e_795_8
  linear_combination hr

theorem publicBatchWrapper86_f15552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 39) = a (.wire 81 35) * a (.virt 16083) := by
  have c49050 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49051 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49052 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_9
  simp only [← c49050, ← c49051, ← c49052] at e_795_9
  have hr := e_795_9
  linear_combination hr

theorem publicBatchWrapper86_f15553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 43) = a (.wire 81 35) * a (.virt 16084) := by
  have c49053 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49054 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49055 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_795_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_10
  simp only [← c49053, ← c49054, ← c49055] at e_795_10
  have hr := e_795_10
  linear_combination hr

theorem publicBatchWrapper86_f15554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 47) = a (.wire 81 35) * a (.virt 16085) := by
  have c49056 := (publicBatchWrapper86_copies1533 a h).1
  have c49057 := (publicBatchWrapper86_copies1533 a h).2.1
  have c49058 := (publicBatchWrapper86_copies1533 a h).2.2.1
  have e_795_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_11
  simp only [← c49056, ← c49057, ← c49058] at e_795_11
  have hr := e_795_11
  linear_combination hr

theorem publicBatchWrapper86_f15555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 51) = a (.wire 81 35) * a (.virt 16086) := by
  have c49059 := (publicBatchWrapper86_copies1533 a h).2.2.2.1
  have c49060 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.1
  have c49061 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.1
  have e_795_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_12
  simp only [← c49059, ← c49060, ← c49061] at e_795_12
  have hr := e_795_12
  linear_combination hr

theorem publicBatchWrapper86_f15556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 55) = a (.wire 81 35) * a (.virt 16087) := by
  have c49062 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.1
  have c49063 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.1
  have c49064 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.1
  have e_795_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_13
  simp only [← c49062, ← c49063, ← c49064] at e_795_13
  have hr := e_795_13
  linear_combination hr

theorem publicBatchWrapper86_f15557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 59) = a (.wire 81 35) * a (.virt 16088) := by
  have c49065 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.1
  have c49066 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49067 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_14
  simp only [← c49065, ← c49066, ← c49067] at e_795_14
  have hr := e_795_14
  linear_combination hr

theorem publicBatchWrapper86_f15558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 63) = a (.wire 81 35) * a (.virt 16089) := by
  have c49068 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49069 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49070 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_15
  simp only [← c49068, ← c49069, ← c49070] at e_795_15
  have hr := e_795_15
  linear_combination hr

theorem publicBatchWrapper86_f15559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 67) = a (.wire 81 35) * a (.virt 16090) := by
  have c49071 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49072 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49073 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_16
  simp only [← c49071, ← c49072, ← c49073] at e_795_16
  have hr := e_795_16
  linear_combination hr

theorem publicBatchWrapper86_f15560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 71) = a (.wire 81 35) * a (.virt 16091) := by
  have c49074 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49075 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49076 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_17
  simp only [← c49074, ← c49075, ← c49076] at e_795_17
  have hr := e_795_17
  linear_combination hr

theorem publicBatchWrapper86_f15561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 75) = a (.wire 81 35) * a (.virt 16092) := by
  have c49077 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49078 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49079 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_18
  simp only [← c49077, ← c49078, ← c49079] at e_795_18
  have hr := e_795_18
  linear_combination hr

theorem publicBatchWrapper86_f15562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 79) = a (.wire 81 35) * a (.virt 16093) := by
  have c49080 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49081 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49082 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_19
  simp only [← c49080, ← c49081, ← c49082] at e_795_19
  have hr := e_795_19
  linear_combination hr

theorem publicBatchWrapper86_f15563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 3) = a (.wire 81 35) * a (.virt 16094) := by
  have c49083 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49084 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49085 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_0
  simp only [← c49083, ← c49084, ← c49085] at e_796_0
  have hr := e_796_0
  linear_combination hr

theorem publicBatchWrapper86_f15564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 7) = a (.wire 81 35) * a (.virt 16095) := by
  have c49086 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49087 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49088 := (publicBatchWrapper86_copies1534 a h).1
  have e_796_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_1
  simp only [← c49086, ← c49087, ← c49088] at e_796_1
  have hr := e_796_1
  linear_combination hr

theorem publicBatchWrapper86_f15565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 11) = a (.wire 81 35) * a (.virt 16096) := by
  have c49089 := (publicBatchWrapper86_copies1534 a h).2.1
  have c49090 := (publicBatchWrapper86_copies1534 a h).2.2.1
  have c49091 := (publicBatchWrapper86_copies1534 a h).2.2.2.1
  have e_796_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_2
  simp only [← c49089, ← c49090, ← c49091] at e_796_2
  have hr := e_796_2
  linear_combination hr

theorem publicBatchWrapper86_f15566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 15) = a (.wire 81 35) * a (.virt 16097) := by
  have c49092 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.1
  have c49093 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.1
  have c49094 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.1
  have e_796_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_3
  simp only [← c49092, ← c49093, ← c49094] at e_796_3
  have hr := e_796_3
  linear_combination hr

theorem publicBatchWrapper86_f15567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 19) = a (.wire 81 35) * a (.virt 16098) := by
  have c49095 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.1
  have c49096 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.1
  have c49097 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.1
  have e_796_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_4
  simp only [← c49095, ← c49096, ← c49097] at e_796_4
  have hr := e_796_4
  linear_combination hr

theorem publicBatchWrapper86_f15568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 23) = a (.wire 81 35) * a (.virt 16099) := by
  have c49098 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49099 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49100 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_5
  simp only [← c49098, ← c49099, ← c49100] at e_796_5
  have hr := e_796_5
  linear_combination hr

theorem publicBatchWrapper86_f15569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 27) = a (.wire 81 35) * a (.virt 16100) := by
  have c49101 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49102 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49103 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_6
  simp only [← c49101, ← c49102, ← c49103] at e_796_6
  have hr := e_796_6
  linear_combination hr

theorem publicBatchWrapper86_f15570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 31) = a (.wire 81 35) * a (.virt 16101) := by
  have c49104 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49105 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49106 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_7
  simp only [← c49104, ← c49105, ← c49106] at e_796_7
  have hr := e_796_7
  linear_combination hr

theorem publicBatchWrapper86_f15571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 35) = a (.wire 81 35) * a (.virt 16102) := by
  have c49107 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49108 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49109 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_8
  simp only [← c49107, ← c49108, ← c49109] at e_796_8
  have hr := e_796_8
  linear_combination hr

theorem publicBatchWrapper86_f15572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 39) = a (.wire 81 35) * a (.virt 16103) := by
  have c49110 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49111 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49112 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_9
  simp only [← c49110, ← c49111, ← c49112] at e_796_9
  have hr := e_796_9
  linear_combination hr

theorem publicBatchWrapper86_f15573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 43) = a (.wire 81 35) * a (.virt 16104) := by
  have c49113 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49114 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49115 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_10
  simp only [← c49113, ← c49114, ← c49115] at e_796_10
  have hr := e_796_10
  linear_combination hr

theorem publicBatchWrapper86_f15574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 47) = a (.wire 81 35) * a (.virt 16105) := by
  have c49116 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49117 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49118 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_11
  simp only [← c49116, ← c49117, ← c49118] at e_796_11
  have hr := e_796_11
  linear_combination hr

theorem publicBatchWrapper86_f15575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 51) = a (.wire 81 35) * a (.virt 16106) := by
  have c49119 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49120 := (publicBatchWrapper86_copies1535 a h).1
  have c49121 := (publicBatchWrapper86_copies1535 a h).2.1
  have e_796_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_12
  simp only [← c49119, ← c49120, ← c49121] at e_796_12
  have hr := e_796_12
  linear_combination hr

theorem publicBatchWrapper86_f15576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 55) = a (.wire 81 35) * a (.virt 16107) := by
  have c49122 := (publicBatchWrapper86_copies1535 a h).2.2.1
  have c49123 := (publicBatchWrapper86_copies1535 a h).2.2.2.1
  have c49124 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.1
  have e_796_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_13
  simp only [← c49122, ← c49123, ← c49124] at e_796_13
  have hr := e_796_13
  linear_combination hr

theorem publicBatchWrapper86_f15577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 59) = a (.wire 81 35) * a (.virt 16108) := by
  have c49125 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.1
  have c49126 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.1
  have c49127 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.1
  have e_796_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_14
  simp only [← c49125, ← c49126, ← c49127] at e_796_14
  have hr := e_796_14
  linear_combination hr

theorem publicBatchWrapper86_f15578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 63) = a (.wire 81 35) * a (.virt 16109) := by
  have c49128 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.1
  have c49129 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.1
  have c49130 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_796_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_15
  simp only [← c49128, ← c49129, ← c49130] at e_796_15
  have hr := e_796_15
  linear_combination hr

theorem publicBatchWrapper86_f15579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 67) = a (.wire 81 35) * a (.virt 16110) := by
  have c49131 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49132 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49133 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_16
  simp only [← c49131, ← c49132, ← c49133] at e_796_16
  have hr := e_796_16
  linear_combination hr

theorem publicBatchWrapper86_f15580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 71) = a (.wire 81 35) * a (.virt 16111) := by
  have c49134 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49135 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49136 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_17
  simp only [← c49134, ← c49135, ← c49136] at e_796_17
  have hr := e_796_17
  linear_combination hr

theorem publicBatchWrapper86_f15581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 75) = a (.wire 81 35) * a (.virt 16112) := by
  have c49137 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49138 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49139 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_18
  simp only [← c49137, ← c49138, ← c49139] at e_796_18
  have hr := e_796_18
  linear_combination hr

theorem publicBatchWrapper86_f15582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 79) = a (.wire 81 35) * a (.virt 16113) := by
  have c49140 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49141 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49142 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_19
  simp only [← c49140, ← c49141, ← c49142] at e_796_19
  have hr := e_796_19
  linear_combination hr

theorem publicBatchWrapper86_f15583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 3) = a (.wire 81 35) * a (.virt 16114) := by
  have c49143 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49144 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49145 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_0
  simp only [← c49143, ← c49144, ← c49145] at e_797_0
  have hr := e_797_0
  linear_combination hr

theorem publicBatchWrapper86_f15584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 7) = a (.wire 81 35) * a (.virt 16115) := by
  have c49146 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49147 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49148 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_1
  simp only [← c49146, ← c49147, ← c49148] at e_797_1
  have hr := e_797_1
  linear_combination hr

theorem publicBatchWrapper86_f15585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 11) = a (.wire 81 35) * a (.virt 16116) := by
  have c49149 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49150 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49151 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_797_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_2
  simp only [← c49149, ← c49150, ← c49151] at e_797_2
  have hr := e_797_2
  linear_combination hr

theorem publicBatchWrapper86_f15586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 15) = a (.wire 81 35) * a (.virt 16117) := by
  have c49152 := (publicBatchWrapper86_copies1536 a h).1
  have c49153 := (publicBatchWrapper86_copies1536 a h).2.1
  have c49154 := (publicBatchWrapper86_copies1536 a h).2.2.1
  have e_797_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_3
  simp only [← c49152, ← c49153, ← c49154] at e_797_3
  have hr := e_797_3
  linear_combination hr

theorem publicBatchWrapper86_f15587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 19) = a (.wire 81 35) * a (.virt 16118) := by
  have c49155 := (publicBatchWrapper86_copies1536 a h).2.2.2.1
  have c49156 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.1
  have c49157 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.1
  have e_797_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_4
  simp only [← c49155, ← c49156, ← c49157] at e_797_4
  have hr := e_797_4
  linear_combination hr

theorem publicBatchWrapper86_f15588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 23) = a (.wire 81 35) * a (.virt 16119) := by
  have c49158 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.1
  have c49159 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.1
  have c49160 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.1
  have e_797_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_5
  simp only [← c49158, ← c49159, ← c49160] at e_797_5
  have hr := e_797_5
  linear_combination hr

theorem publicBatchWrapper86_f15589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 27) = a (.wire 81 35) * a (.virt 16120) := by
  have c49161 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.1
  have c49162 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49163 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_6
  simp only [← c49161, ← c49162, ← c49163] at e_797_6
  have hr := e_797_6
  linear_combination hr

theorem publicBatchWrapper86_f15590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 31) = a (.wire 81 35) * a (.virt 16121) := by
  have c49164 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49165 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49166 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_7
  simp only [← c49164, ← c49165, ← c49166] at e_797_7
  have hr := e_797_7
  linear_combination hr

theorem publicBatchWrapper86_f15591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 35) = a (.wire 81 35) * a (.virt 16122) := by
  have c49167 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49168 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49169 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_8
  simp only [← c49167, ← c49168, ← c49169] at e_797_8
  have hr := e_797_8
  linear_combination hr

theorem publicBatchWrapper86_f15592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 39) = a (.wire 81 35) * a (.virt 16123) := by
  have c49170 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49171 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49172 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_9
  simp only [← c49170, ← c49171, ← c49172] at e_797_9
  have hr := e_797_9
  linear_combination hr

theorem publicBatchWrapper86_f15593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 43) = a (.wire 81 35) * a (.virt 16124) := by
  have c49173 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49174 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49175 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_10
  simp only [← c49173, ← c49174, ← c49175] at e_797_10
  have hr := e_797_10
  linear_combination hr

theorem publicBatchWrapper86_f15594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 47) = a (.wire 81 35) * a (.virt 16125) := by
  have c49176 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49177 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49178 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_11
  simp only [← c49176, ← c49177, ← c49178] at e_797_11
  have hr := e_797_11
  linear_combination hr

theorem publicBatchWrapper86_f15595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 51) = a (.wire 81 35) * a (.virt 16126) := by
  have c49179 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49180 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49181 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_12
  simp only [← c49179, ← c49180, ← c49181] at e_797_12
  have hr := e_797_12
  linear_combination hr

theorem publicBatchWrapper86_f15596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 55) = a (.wire 81 35) * a (.virt 16127) := by
  have c49182 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49183 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49184 := (publicBatchWrapper86_copies1537 a h).1
  have e_797_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_13
  simp only [← c49182, ← c49183, ← c49184] at e_797_13
  have hr := e_797_13
  linear_combination hr

theorem publicBatchWrapper86_f15597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 59) = a (.wire 81 35) * a (.virt 16128) := by
  have c49185 := (publicBatchWrapper86_copies1537 a h).2.1
  have c49186 := (publicBatchWrapper86_copies1537 a h).2.2.1
  have c49187 := (publicBatchWrapper86_copies1537 a h).2.2.2.1
  have e_797_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_14
  simp only [← c49185, ← c49186, ← c49187] at e_797_14
  have hr := e_797_14
  linear_combination hr

theorem publicBatchWrapper86_f15598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 63) = a (.wire 81 35) * a (.virt 16129) := by
  have c49188 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.1
  have c49189 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.1
  have c49190 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.1
  have e_797_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_15
  simp only [← c49188, ← c49189, ← c49190] at e_797_15
  have hr := e_797_15
  linear_combination hr

theorem publicBatchWrapper86_f15599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 67) = a (.wire 81 35) * a (.virt 16130) := by
  have c49191 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.1
  have c49192 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.1
  have c49193 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.1
  have e_797_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_16
  simp only [← c49191, ← c49192, ← c49193] at e_797_16
  have hr := e_797_16
  linear_combination hr

theorem publicBatchWrapper86_f15600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 71) = a (.wire 81 35) * a (.virt 16131) := by
  have c49194 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49195 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49196 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_17
  simp only [← c49194, ← c49195, ← c49196] at e_797_17
  have hr := e_797_17
  linear_combination hr

theorem publicBatchWrapper86_f15601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 75) = a (.wire 81 35) * a (.virt 16132) := by
  have c49197 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49198 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49199 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_18
  simp only [← c49197, ← c49198, ← c49199] at e_797_18
  have hr := e_797_18
  linear_combination hr

theorem publicBatchWrapper86_f15602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 79) = a (.wire 81 35) * a (.virt 16133) := by
  have c49200 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49201 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49202 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_19
  simp only [← c49200, ← c49201, ← c49202] at e_797_19
  have hr := e_797_19
  linear_combination hr

theorem publicBatchWrapper86_f15603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 3) = a (.wire 81 35) * a (.virt 16134) := by
  have c49203 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49204 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49205 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_0
  simp only [← c49203, ← c49204, ← c49205] at e_798_0
  have hr := e_798_0
  linear_combination hr

theorem publicBatchWrapper86_f15604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 7) = a (.wire 81 35) * a (.virt 16135) := by
  have c49206 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49207 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49208 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_1
  simp only [← c49206, ← c49207, ← c49208] at e_798_1
  have hr := e_798_1
  linear_combination hr

theorem publicBatchWrapper86_f15605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 11) = a (.wire 81 35) * a (.virt 16136) := by
  have c49209 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49210 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49211 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_2
  simp only [← c49209, ← c49210, ← c49211] at e_798_2
  have hr := e_798_2
  linear_combination hr

theorem publicBatchWrapper86_f15606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 15) = a (.wire 81 35) * a (.virt 16137) := by
  have c49212 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49213 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49214 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_3
  simp only [← c49212, ← c49213, ← c49214] at e_798_3
  have hr := e_798_3
  linear_combination hr

theorem publicBatchWrapper86_f15607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 19) = a (.wire 81 35) * a (.virt 16138) := by
  have c49215 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49216 := (publicBatchWrapper86_copies1538 a h).1
  have c49217 := (publicBatchWrapper86_copies1538 a h).2.1
  have e_798_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_4
  simp only [← c49215, ← c49216, ← c49217] at e_798_4
  have hr := e_798_4
  linear_combination hr

theorem publicBatchWrapper86_f15608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 23) = a (.wire 81 35) * a (.virt 16139) := by
  have c49218 := (publicBatchWrapper86_copies1538 a h).2.2.1
  have c49219 := (publicBatchWrapper86_copies1538 a h).2.2.2.1
  have c49220 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.1
  have e_798_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_5
  simp only [← c49218, ← c49219, ← c49220] at e_798_5
  have hr := e_798_5
  linear_combination hr

theorem publicBatchWrapper86_f15609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 27) = a (.wire 81 35) * a (.virt 16140) := by
  have c49221 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.1
  have c49222 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.1
  have c49223 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.1
  have e_798_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_6
  simp only [← c49221, ← c49222, ← c49223] at e_798_6
  have hr := e_798_6
  linear_combination hr

theorem publicBatchWrapper86_f15610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 31) = a (.wire 81 35) * a (.virt 16141) := by
  have c49224 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.1
  have c49225 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.1
  have c49226 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_798_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_7
  simp only [← c49224, ← c49225, ← c49226] at e_798_7
  have hr := e_798_7
  linear_combination hr

theorem publicBatchWrapper86_f15611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 35) = a (.wire 81 35) * a (.virt 16142) := by
  have c49227 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49228 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49229 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_8
  simp only [← c49227, ← c49228, ← c49229] at e_798_8
  have hr := e_798_8
  linear_combination hr

theorem publicBatchWrapper86_f15612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 39) = a (.wire 81 35) * a (.virt 16143) := by
  have c49230 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49231 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49232 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_9
  simp only [← c49230, ← c49231, ← c49232] at e_798_9
  have hr := e_798_9
  linear_combination hr

theorem publicBatchWrapper86_f15613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 43) = a (.wire 81 35) * a (.virt 16144) := by
  have c49233 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49234 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49235 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_10
  simp only [← c49233, ← c49234, ← c49235] at e_798_10
  have hr := e_798_10
  linear_combination hr

theorem publicBatchWrapper86_f15614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 47) = a (.wire 81 35) * a (.virt 16145) := by
  have c49236 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49237 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49238 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_11
  simp only [← c49236, ← c49237, ← c49238] at e_798_11
  have hr := e_798_11
  linear_combination hr

theorem publicBatchWrapper86_f15615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 51) = a (.wire 81 35) * a (.virt 16146) := by
  have c49239 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49240 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49241 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_12
  simp only [← c49239, ← c49240, ← c49241] at e_798_12
  have hr := e_798_12
  linear_combination hr

theorem publicBatchWrapper86_f15616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 55) = a (.wire 81 35) * a (.virt 16147) := by
  have c49242 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49243 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49244 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_13
  simp only [← c49242, ← c49243, ← c49244] at e_798_13
  have hr := e_798_13
  linear_combination hr

theorem publicBatchWrapper86_f15617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 59) = a (.wire 81 35) * a (.virt 16148) := by
  have c49245 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49246 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49247 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_798_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_14
  simp only [← c49245, ← c49246, ← c49247] at e_798_14
  have hr := e_798_14
  linear_combination hr

theorem publicBatchWrapper86_f15618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 63) = a (.wire 81 35) * a (.virt 16149) := by
  have c49248 := (publicBatchWrapper86_copies1539 a h).1
  have c49249 := (publicBatchWrapper86_copies1539 a h).2.1
  have c49250 := (publicBatchWrapper86_copies1539 a h).2.2.1
  have e_798_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_15
  simp only [← c49248, ← c49249, ← c49250] at e_798_15
  have hr := e_798_15
  linear_combination hr

theorem publicBatchWrapper86_f15619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 67) = a (.wire 81 35) * a (.virt 16150) := by
  have c49251 := (publicBatchWrapper86_copies1539 a h).2.2.2.1
  have c49252 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.1
  have c49253 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.1
  have e_798_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_16
  simp only [← c49251, ← c49252, ← c49253] at e_798_16
  have hr := e_798_16
  linear_combination hr

theorem publicBatchWrapper86_f15620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 71) = a (.wire 81 35) * a (.virt 16151) := by
  have c49254 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.1
  have c49255 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.1
  have c49256 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.1
  have e_798_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_17
  simp only [← c49254, ← c49255, ← c49256] at e_798_17
  have hr := e_798_17
  linear_combination hr

theorem publicBatchWrapper86_f15621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 75) = a (.wire 81 35) * a (.virt 16152) := by
  have c49257 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.1
  have c49258 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49259 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_18
  simp only [← c49257, ← c49258, ← c49259] at e_798_18
  have hr := e_798_18
  linear_combination hr

theorem publicBatchWrapper86_f15622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 79) = a (.wire 81 35) * a (.virt 16153) := by
  have c49260 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49261 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49262 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_19
  simp only [← c49260, ← c49261, ← c49262] at e_798_19
  have hr := e_798_19
  linear_combination hr

theorem publicBatchWrapper86_f15623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 3) = a (.wire 81 35) * a (.virt 16154) := by
  have c49263 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49264 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49265 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_0
  simp only [← c49263, ← c49264, ← c49265] at e_799_0
  have hr := e_799_0
  linear_combination hr

theorem publicBatchWrapper86_f15624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 7) = a (.wire 81 35) * a (.virt 16155) := by
  have c49266 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49267 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49268 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_1
  simp only [← c49266, ← c49267, ← c49268] at e_799_1
  have hr := e_799_1
  linear_combination hr

theorem publicBatchWrapper86_f15625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 11) = a (.wire 81 35) * a (.virt 16156) := by
  have c49269 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49270 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49271 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_2
  simp only [← c49269, ← c49270, ← c49271] at e_799_2
  have hr := e_799_2
  linear_combination hr

theorem publicBatchWrapper86_f15626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 15) = a (.wire 81 35) * a (.virt 16157) := by
  have c49272 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49273 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49274 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_3
  simp only [← c49272, ← c49273, ← c49274] at e_799_3
  have hr := e_799_3
  linear_combination hr

theorem publicBatchWrapper86_f15627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 19) = a (.wire 81 35) * a (.virt 16158) := by
  have c49275 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49276 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49277 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_4
  simp only [← c49275, ← c49276, ← c49277] at e_799_4
  have hr := e_799_4
  linear_combination hr

theorem publicBatchWrapper86_f15628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 23) = a (.wire 81 35) * a (.virt 16159) := by
  have c49278 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49279 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49280 := (publicBatchWrapper86_copies1540 a h).1
  have e_799_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_5
  simp only [← c49278, ← c49279, ← c49280] at e_799_5
  have hr := e_799_5
  linear_combination hr

theorem publicBatchWrapper86_f15629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 27) = a (.wire 81 35) * a (.virt 16160) := by
  have c49281 := (publicBatchWrapper86_copies1540 a h).2.1
  have c49282 := (publicBatchWrapper86_copies1540 a h).2.2.1
  have c49283 := (publicBatchWrapper86_copies1540 a h).2.2.2.1
  have e_799_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_6
  simp only [← c49281, ← c49282, ← c49283] at e_799_6
  have hr := e_799_6
  linear_combination hr

theorem publicBatchWrapper86_f15630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 31) = a (.wire 81 35) * a (.virt 16161) := by
  have c49284 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.1
  have c49285 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.1
  have c49286 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.1
  have e_799_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_7
  simp only [← c49284, ← c49285, ← c49286] at e_799_7
  have hr := e_799_7
  linear_combination hr

theorem publicBatchWrapper86_f15631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 35) = a (.wire 81 35) * a (.virt 16162) := by
  have c49287 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.1
  have c49288 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.1
  have c49289 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.1
  have e_799_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_8
  simp only [← c49287, ← c49288, ← c49289] at e_799_8
  have hr := e_799_8
  linear_combination hr

theorem publicBatchWrapper86_f15632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 39) = a (.wire 81 35) * a (.virt 16163) := by
  have c49290 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49291 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49292 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_9
  simp only [← c49290, ← c49291, ← c49292] at e_799_9
  have hr := e_799_9
  linear_combination hr

theorem publicBatchWrapper86_f15633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 43) = a (.wire 81 35) * a (.virt 16164) := by
  have c49293 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49294 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49295 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_10
  simp only [← c49293, ← c49294, ← c49295] at e_799_10
  have hr := e_799_10
  linear_combination hr

theorem publicBatchWrapper86_f15634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 47) = a (.wire 81 35) * a (.virt 16165) := by
  have c49296 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49297 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49298 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_11
  simp only [← c49296, ← c49297, ← c49298] at e_799_11
  have hr := e_799_11
  linear_combination hr

theorem publicBatchWrapper86_f15635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 51) = a (.wire 81 35) * a (.virt 16166) := by
  have c49299 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49300 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49301 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_12
  simp only [← c49299, ← c49300, ← c49301] at e_799_12
  have hr := e_799_12
  linear_combination hr

theorem publicBatchWrapper86_f15636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 55) = a (.wire 81 35) * a (.virt 16167) := by
  have c49302 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49303 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49304 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_13
  simp only [← c49302, ← c49303, ← c49304] at e_799_13
  have hr := e_799_13
  linear_combination hr

theorem publicBatchWrapper86_f15637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 59) = a (.wire 81 35) * a (.virt 16168) := by
  have c49305 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49306 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49307 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_14
  simp only [← c49305, ← c49306, ← c49307] at e_799_14
  have hr := e_799_14
  linear_combination hr

theorem publicBatchWrapper86_f15638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 63) = a (.wire 81 35) * a (.virt 16169) := by
  have c49308 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49309 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49310 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_15
  simp only [← c49308, ← c49309, ← c49310] at e_799_15
  have hr := e_799_15
  linear_combination hr

theorem publicBatchWrapper86_f15639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 67) = a (.wire 81 71) * a (.virt 16210) := by
  have c49311 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49312 := (publicBatchWrapper86_copies1541 a h).1
  have c49313 := (publicBatchWrapper86_copies1541 a h).2.1
  have e_799_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_16
  simp only [← c49311, ← c49312, ← c49313] at e_799_16
  have hr := e_799_16
  linear_combination hr

theorem publicBatchWrapper86_f15640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 71) = a (.wire 81 71) * a (.virt 16211) := by
  have c49314 := (publicBatchWrapper86_copies1541 a h).2.2.1
  have c49315 := (publicBatchWrapper86_copies1541 a h).2.2.2.1
  have c49316 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.1
  have e_799_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_17
  simp only [← c49314, ← c49315, ← c49316] at e_799_17
  have hr := e_799_17
  linear_combination hr

theorem publicBatchWrapper86_f15641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 75) = a (.wire 81 71) * a (.virt 16212) := by
  have c49317 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.1
  have c49318 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.1
  have c49319 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.1
  have e_799_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_18
  simp only [← c49317, ← c49318, ← c49319] at e_799_18
  have hr := e_799_18
  linear_combination hr

theorem publicBatchWrapper86_f15642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 79) = a (.wire 81 71) * a (.virt 16213) := by
  have c49320 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.1
  have c49321 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.1
  have c49322 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_799_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_19
  simp only [← c49320, ← c49321, ← c49322] at e_799_19
  have hr := e_799_19
  linear_combination hr

theorem publicBatchWrapper86_f15643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 3) = a (.wire 81 71) * a (.virt 16214) := by
  have c49323 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49324 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49325 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_0
  simp only [← c49323, ← c49324, ← c49325] at e_800_0
  have hr := e_800_0
  linear_combination hr

theorem publicBatchWrapper86_f15644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 7) = a (.wire 81 71) * a (.virt 16215) := by
  have c49326 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49327 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49328 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_1
  simp only [← c49326, ← c49327, ← c49328] at e_800_1
  have hr := e_800_1
  linear_combination hr

theorem publicBatchWrapper86_f15645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 11) = a (.wire 81 71) * a (.virt 16216) := by
  have c49329 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49330 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49331 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_2
  simp only [← c49329, ← c49330, ← c49331] at e_800_2
  have hr := e_800_2
  linear_combination hr

theorem publicBatchWrapper86_f15646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 15) = a (.wire 81 71) * a (.virt 16217) := by
  have c49332 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49333 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49334 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_3
  simp only [← c49332, ← c49333, ← c49334] at e_800_3
  have hr := e_800_3
  linear_combination hr

theorem publicBatchWrapper86_f15647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 19) = a (.wire 81 71) * a (.virt 16218) := by
  have c49335 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49336 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49337 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_4
  simp only [← c49335, ← c49336, ← c49337] at e_800_4
  have hr := e_800_4
  linear_combination hr

theorem publicBatchWrapper86_f15648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 23) = a (.wire 81 71) * a (.virt 16219) := by
  have c49338 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49339 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49340 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_5
  simp only [← c49338, ← c49339, ← c49340] at e_800_5
  have hr := e_800_5
  linear_combination hr

theorem publicBatchWrapper86_f15649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 27) = a (.wire 81 71) * a (.virt 16220) := by
  have c49341 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49342 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49343 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_800_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_6
  simp only [← c49341, ← c49342, ← c49343] at e_800_6
  have hr := e_800_6
  linear_combination hr

theorem publicBatchWrapper86_f15650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 31) = a (.wire 81 71) * a (.virt 16221) := by
  have c49344 := (publicBatchWrapper86_copies1542 a h).1
  have c49345 := (publicBatchWrapper86_copies1542 a h).2.1
  have c49346 := (publicBatchWrapper86_copies1542 a h).2.2.1
  have e_800_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_7
  simp only [← c49344, ← c49345, ← c49346] at e_800_7
  have hr := e_800_7
  linear_combination hr

theorem publicBatchWrapper86_f15651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 35) = a (.wire 81 71) * a (.virt 16222) := by
  have c49347 := (publicBatchWrapper86_copies1542 a h).2.2.2.1
  have c49348 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.1
  have c49349 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.1
  have e_800_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_8
  simp only [← c49347, ← c49348, ← c49349] at e_800_8
  have hr := e_800_8
  linear_combination hr

theorem publicBatchWrapper86_f15652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 39) = a (.wire 81 71) * a (.virt 16223) := by
  have c49350 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.1
  have c49351 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.1
  have c49352 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.1
  have e_800_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_9
  simp only [← c49350, ← c49351, ← c49352] at e_800_9
  have hr := e_800_9
  linear_combination hr

theorem publicBatchWrapper86_f15653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 43) = a (.wire 81 71) * a (.virt 16224) := by
  have c49353 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.1
  have c49354 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49355 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_10
  simp only [← c49353, ← c49354, ← c49355] at e_800_10
  have hr := e_800_10
  linear_combination hr

theorem publicBatchWrapper86_f15654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 47) = a (.wire 81 71) * a (.virt 16225) := by
  have c49356 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49357 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49358 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_11
  simp only [← c49356, ← c49357, ← c49358] at e_800_11
  have hr := e_800_11
  linear_combination hr

theorem publicBatchWrapper86_f15655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 51) = a (.wire 81 71) * a (.virt 16226) := by
  have c49359 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49360 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49361 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_12
  simp only [← c49359, ← c49360, ← c49361] at e_800_12
  have hr := e_800_12
  linear_combination hr

theorem publicBatchWrapper86_f15656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 55) = a (.wire 81 71) * a (.virt 16227) := by
  have c49362 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49363 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49364 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_13
  simp only [← c49362, ← c49363, ← c49364] at e_800_13
  have hr := e_800_13
  linear_combination hr

theorem publicBatchWrapper86_f15657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 59) = a (.wire 81 71) * a (.virt 16228) := by
  have c49365 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49366 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49367 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_14
  simp only [← c49365, ← c49366, ← c49367] at e_800_14
  have hr := e_800_14
  linear_combination hr

theorem publicBatchWrapper86_f15658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 63) = a (.wire 81 71) * a (.virt 16229) := by
  have c49368 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49369 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49370 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_15
  simp only [← c49368, ← c49369, ← c49370] at e_800_15
  have hr := e_800_15
  linear_combination hr

theorem publicBatchWrapper86_f15659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 67) = a (.wire 81 71) * a (.virt 16230) := by
  have c49371 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49372 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49373 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_16
  simp only [← c49371, ← c49372, ← c49373] at e_800_16
  have hr := e_800_16
  linear_combination hr

theorem publicBatchWrapper86_f15660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 71) = a (.wire 81 71) * a (.virt 16231) := by
  have c49374 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49375 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49376 := (publicBatchWrapper86_copies1543 a h).1
  have e_800_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_17
  simp only [← c49374, ← c49375, ← c49376] at e_800_17
  have hr := e_800_17
  linear_combination hr

theorem publicBatchWrapper86_f15661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 75) = a (.wire 81 71) * a (.virt 16232) := by
  have c49377 := (publicBatchWrapper86_copies1543 a h).2.1
  have c49378 := (publicBatchWrapper86_copies1543 a h).2.2.1
  have c49379 := (publicBatchWrapper86_copies1543 a h).2.2.2.1
  have e_800_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_18
  simp only [← c49377, ← c49378, ← c49379] at e_800_18
  have hr := e_800_18
  linear_combination hr

theorem publicBatchWrapper86_f15662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 79) = a (.wire 81 71) * a (.virt 16233) := by
  have c49380 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.1
  have c49381 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.1
  have c49382 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.1
  have e_800_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_19
  simp only [← c49380, ← c49381, ← c49382] at e_800_19
  have hr := e_800_19
  linear_combination hr

theorem publicBatchWrapper86_f15663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 3) = a (.wire 81 71) * a (.virt 16234) := by
  have c49383 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.1
  have c49384 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.1
  have c49385 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.1
  have e_801_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_0
  simp only [← c49383, ← c49384, ← c49385] at e_801_0
  have hr := e_801_0
  linear_combination hr

theorem publicBatchWrapper86_f15664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 7) = a (.wire 81 71) * a (.virt 16235) := by
  have c49386 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49387 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49388 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_1
  simp only [← c49386, ← c49387, ← c49388] at e_801_1
  have hr := e_801_1
  linear_combination hr

theorem publicBatchWrapper86_f15665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 11) = a (.wire 81 71) * a (.virt 16236) := by
  have c49389 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49390 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49391 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_2
  simp only [← c49389, ← c49390, ← c49391] at e_801_2
  have hr := e_801_2
  linear_combination hr

theorem publicBatchWrapper86_f15666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 15) = a (.wire 81 71) * a (.virt 16237) := by
  have c49392 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49393 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49394 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_3
  simp only [← c49392, ← c49393, ← c49394] at e_801_3
  have hr := e_801_3
  linear_combination hr

theorem publicBatchWrapper86_f15667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 19) = a (.wire 81 71) * a (.virt 16238) := by
  have c49395 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49396 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49397 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_4
  simp only [← c49395, ← c49396, ← c49397] at e_801_4
  have hr := e_801_4
  linear_combination hr

theorem publicBatchWrapper86_f15668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 23) = a (.wire 81 71) * a (.virt 16239) := by
  have c49398 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49399 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49400 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_5
  simp only [← c49398, ← c49399, ← c49400] at e_801_5
  have hr := e_801_5
  linear_combination hr

theorem publicBatchWrapper86_f15669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 27) = a (.wire 81 71) * a (.virt 16240) := by
  have c49401 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49402 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49403 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_6
  simp only [← c49401, ← c49402, ← c49403] at e_801_6
  have hr := e_801_6
  linear_combination hr

theorem publicBatchWrapper86_f15670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 31) = a (.wire 81 71) * a (.virt 16241) := by
  have c49404 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49405 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49406 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_7
  simp only [← c49404, ← c49405, ← c49406] at e_801_7
  have hr := e_801_7
  linear_combination hr

theorem publicBatchWrapper86_f15671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 35) = a (.wire 81 71) * a (.virt 16242) := by
  have c49407 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49408 := (publicBatchWrapper86_copies1544 a h).1
  have c49409 := (publicBatchWrapper86_copies1544 a h).2.1
  have e_801_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_8
  simp only [← c49407, ← c49408, ← c49409] at e_801_8
  have hr := e_801_8
  linear_combination hr

theorem publicBatchWrapper86_f15672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 39) = a (.wire 81 71) * a (.virt 16243) := by
  have c49410 := (publicBatchWrapper86_copies1544 a h).2.2.1
  have c49411 := (publicBatchWrapper86_copies1544 a h).2.2.2.1
  have c49412 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.1
  have e_801_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_9
  simp only [← c49410, ← c49411, ← c49412] at e_801_9
  have hr := e_801_9
  linear_combination hr

theorem publicBatchWrapper86_f15673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 43) = a (.wire 81 71) * a (.virt 16244) := by
  have c49413 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.1
  have c49414 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.1
  have c49415 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.1
  have e_801_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_10
  simp only [← c49413, ← c49414, ← c49415] at e_801_10
  have hr := e_801_10
  linear_combination hr

theorem publicBatchWrapper86_f15674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 47) = a (.wire 81 71) * a (.virt 16245) := by
  have c49416 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.1
  have c49417 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.1
  have c49418 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_801_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_11
  simp only [← c49416, ← c49417, ← c49418] at e_801_11
  have hr := e_801_11
  linear_combination hr

theorem publicBatchWrapper86_f15675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 51) = a (.wire 81 71) * a (.virt 16246) := by
  have c49419 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49420 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49421 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_12
  simp only [← c49419, ← c49420, ← c49421] at e_801_12
  have hr := e_801_12
  linear_combination hr

theorem publicBatchWrapper86_f15676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 55) = a (.wire 81 71) * a (.virt 16247) := by
  have c49422 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49423 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49424 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_13
  simp only [← c49422, ← c49423, ← c49424] at e_801_13
  have hr := e_801_13
  linear_combination hr

theorem publicBatchWrapper86_f15677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 59) = a (.wire 81 71) * a (.virt 16248) := by
  have c49425 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49426 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49427 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_14
  simp only [← c49425, ← c49426, ← c49427] at e_801_14
  have hr := e_801_14
  linear_combination hr

theorem publicBatchWrapper86_f15678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 63) = a (.wire 81 71) * a (.virt 16249) := by
  have c49428 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49429 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49430 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_15
  simp only [← c49428, ← c49429, ← c49430] at e_801_15
  have hr := e_801_15
  linear_combination hr

theorem publicBatchWrapper86_f15679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 67) = a (.wire 81 71) * a (.virt 16250) := by
  have c49431 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49432 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49433 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_16
  simp only [← c49431, ← c49432, ← c49433] at e_801_16
  have hr := e_801_16
  linear_combination hr

theorem publicBatchWrapper86_f15680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 71) = a (.wire 81 71) * a (.virt 16251) := by
  have c49434 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49435 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49436 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_17
  simp only [← c49434, ← c49435, ← c49436] at e_801_17
  have hr := e_801_17
  linear_combination hr

theorem publicBatchWrapper86_f15681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 75) = a (.wire 81 71) * a (.virt 16252) := by
  have c49437 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49438 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49439 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_801_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_18
  simp only [← c49437, ← c49438, ← c49439] at e_801_18
  have hr := e_801_18
  linear_combination hr

theorem publicBatchWrapper86_f15682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 79) = a (.wire 81 71) * a (.virt 16253) := by
  have c49440 := (publicBatchWrapper86_copies1545 a h).1
  have c49441 := (publicBatchWrapper86_copies1545 a h).2.1
  have c49442 := (publicBatchWrapper86_copies1545 a h).2.2.1
  have e_801_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_19
  simp only [← c49440, ← c49441, ← c49442] at e_801_19
  have hr := e_801_19
  linear_combination hr

theorem publicBatchWrapper86_f15683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 3) = a (.wire 81 71) * a (.virt 16254) := by
  have c49443 := (publicBatchWrapper86_copies1545 a h).2.2.2.1
  have c49444 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.1
  have c49445 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.1
  have e_802_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_0
  simp only [← c49443, ← c49444, ← c49445] at e_802_0
  have hr := e_802_0
  linear_combination hr

theorem publicBatchWrapper86_f15684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 7) = a (.wire 81 71) * a (.virt 16255) := by
  have c49446 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.1
  have c49447 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.1
  have c49448 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.1
  have e_802_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_1
  simp only [← c49446, ← c49447, ← c49448] at e_802_1
  have hr := e_802_1
  linear_combination hr

theorem publicBatchWrapper86_f15685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 11) = a (.wire 81 71) * a (.virt 16256) := by
  have c49449 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.1
  have c49450 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49451 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_2
  simp only [← c49449, ← c49450, ← c49451] at e_802_2
  have hr := e_802_2
  linear_combination hr

theorem publicBatchWrapper86_f15686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 15) = a (.wire 81 71) * a (.virt 16257) := by
  have c49452 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49453 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49454 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_3
  simp only [← c49452, ← c49453, ← c49454] at e_802_3
  have hr := e_802_3
  linear_combination hr

theorem publicBatchWrapper86_f15687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 19) = a (.wire 81 71) * a (.virt 16258) := by
  have c49455 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49456 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49457 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_4
  simp only [← c49455, ← c49456, ← c49457] at e_802_4
  have hr := e_802_4
  linear_combination hr

theorem publicBatchWrapper86_f15688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 23) = a (.wire 81 71) * a (.virt 16259) := by
  have c49458 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49459 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49460 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_5
  simp only [← c49458, ← c49459, ← c49460] at e_802_5
  have hr := e_802_5
  linear_combination hr

theorem publicBatchWrapper86_f15689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 27) = a (.wire 81 71) * a (.virt 16260) := by
  have c49461 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49462 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49463 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_6
  simp only [← c49461, ← c49462, ← c49463] at e_802_6
  have hr := e_802_6
  linear_combination hr

theorem publicBatchWrapper86_f15690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 31) = a (.wire 81 71) * a (.virt 16261) := by
  have c49464 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49465 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49466 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_7
  simp only [← c49464, ← c49465, ← c49466] at e_802_7
  have hr := e_802_7
  linear_combination hr

theorem publicBatchWrapper86_f15691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 35) = a (.wire 81 71) * a (.virt 16262) := by
  have c49467 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49468 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49469 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_8
  simp only [← c49467, ← c49468, ← c49469] at e_802_8
  have hr := e_802_8
  linear_combination hr

theorem publicBatchWrapper86_f15692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 39) = a (.wire 81 71) * a (.virt 16263) := by
  have c49470 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49471 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49472 := (publicBatchWrapper86_copies1546 a h).1
  have e_802_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_9
  simp only [← c49470, ← c49471, ← c49472] at e_802_9
  have hr := e_802_9
  linear_combination hr

theorem publicBatchWrapper86_f15693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 43) = a (.wire 81 71) * a (.virt 16264) := by
  have c49473 := (publicBatchWrapper86_copies1546 a h).2.1
  have c49474 := (publicBatchWrapper86_copies1546 a h).2.2.1
  have c49475 := (publicBatchWrapper86_copies1546 a h).2.2.2.1
  have e_802_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_10
  simp only [← c49473, ← c49474, ← c49475] at e_802_10
  have hr := e_802_10
  linear_combination hr

theorem publicBatchWrapper86_f15694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 47) = a (.wire 81 71) * a (.virt 16265) := by
  have c49476 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.1
  have c49477 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.1
  have c49478 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.1
  have e_802_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_11
  simp only [← c49476, ← c49477, ← c49478] at e_802_11
  have hr := e_802_11
  linear_combination hr

theorem publicBatchWrapper86_f15695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 51) = a (.wire 81 71) * a (.virt 16266) := by
  have c49479 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.1
  have c49480 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.1
  have c49481 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.1
  have e_802_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_12
  simp only [← c49479, ← c49480, ← c49481] at e_802_12
  have hr := e_802_12
  linear_combination hr

theorem publicBatchWrapper86_f15696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 55) = a (.wire 81 71) * a (.virt 16267) := by
  have c49482 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49483 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49484 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_13
  simp only [← c49482, ← c49483, ← c49484] at e_802_13
  have hr := e_802_13
  linear_combination hr

theorem publicBatchWrapper86_f15697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 59) = a (.wire 81 71) * a (.virt 16268) := by
  have c49485 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49486 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49487 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_14
  simp only [← c49485, ← c49486, ← c49487] at e_802_14
  have hr := e_802_14
  linear_combination hr

theorem publicBatchWrapper86_f15698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 63) = a (.wire 81 71) * a (.virt 16269) := by
  have c49488 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49489 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49490 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_15
  simp only [← c49488, ← c49489, ← c49490] at e_802_15
  have hr := e_802_15
  linear_combination hr

theorem publicBatchWrapper86_f15699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 67) = a (.wire 81 71) * a (.virt 16270) := by
  have c49491 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49492 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49493 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_16
  simp only [← c49491, ← c49492, ← c49493] at e_802_16
  have hr := e_802_16
  linear_combination hr

theorem publicBatchWrapper86_f15700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 71) = a (.wire 81 71) * a (.virt 16271) := by
  have c49494 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49495 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49496 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_17
  simp only [← c49494, ← c49495, ← c49496] at e_802_17
  have hr := e_802_17
  linear_combination hr

theorem publicBatchWrapper86_f15701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 75) = a (.wire 81 71) * a (.virt 16272) := by
  have c49497 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49498 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49499 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_18
  simp only [← c49497, ← c49498, ← c49499] at e_802_18
  have hr := e_802_18
  linear_combination hr

theorem publicBatchWrapper86_f15702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 79) = a (.wire 81 71) * a (.virt 16273) := by
  have c49500 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49501 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49502 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_19
  simp only [← c49500, ← c49501, ← c49502] at e_802_19
  have hr := e_802_19
  linear_combination hr

theorem publicBatchWrapper86_f15703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 3) = a (.wire 81 71) * a (.virt 16274) := by
  have c49503 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49504 := (publicBatchWrapper86_copies1547 a h).1
  have c49505 := (publicBatchWrapper86_copies1547 a h).2.1
  have e_803_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_0
  simp only [← c49503, ← c49504, ← c49505] at e_803_0
  have hr := e_803_0
  linear_combination hr

theorem publicBatchWrapper86_f15704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 7) = a (.wire 81 71) * a (.virt 16275) := by
  have c49506 := (publicBatchWrapper86_copies1547 a h).2.2.1
  have c49507 := (publicBatchWrapper86_copies1547 a h).2.2.2.1
  have c49508 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.1
  have e_803_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_1
  simp only [← c49506, ← c49507, ← c49508] at e_803_1
  have hr := e_803_1
  linear_combination hr

theorem publicBatchWrapper86_f15705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 11) = a (.wire 81 71) * a (.virt 16276) := by
  have c49509 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.1
  have c49510 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.1
  have c49511 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.1
  have e_803_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_2
  simp only [← c49509, ← c49510, ← c49511] at e_803_2
  have hr := e_803_2
  linear_combination hr

theorem publicBatchWrapper86_f15706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 15) = a (.wire 81 71) * a (.virt 16277) := by
  have c49512 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.1
  have c49513 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.1
  have c49514 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_803_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_3
  simp only [← c49512, ← c49513, ← c49514] at e_803_3
  have hr := e_803_3
  linear_combination hr

theorem publicBatchWrapper86_f15707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 19) = a (.wire 81 71) * a (.virt 16278) := by
  have c49515 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49516 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49517 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_4
  simp only [← c49515, ← c49516, ← c49517] at e_803_4
  have hr := e_803_4
  linear_combination hr

theorem publicBatchWrapper86_f15708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 23) = a (.wire 81 71) * a (.virt 16279) := by
  have c49518 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49519 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49520 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_5
  simp only [← c49518, ← c49519, ← c49520] at e_803_5
  have hr := e_803_5
  linear_combination hr

theorem publicBatchWrapper86_f15709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 27) = a (.wire 81 71) * a (.virt 16280) := by
  have c49521 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49522 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49523 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_6
  simp only [← c49521, ← c49522, ← c49523] at e_803_6
  have hr := e_803_6
  linear_combination hr

theorem publicBatchWrapper86_f15710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 31) = a (.wire 81 71) * a (.virt 16281) := by
  have c49524 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49525 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49526 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_7
  simp only [← c49524, ← c49525, ← c49526] at e_803_7
  have hr := e_803_7
  linear_combination hr

end Plonky2Spec.Generated
