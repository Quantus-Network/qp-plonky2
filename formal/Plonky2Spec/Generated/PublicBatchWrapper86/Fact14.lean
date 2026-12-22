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

theorem publicBatchWrapper86_f13711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 35) = a (.wire 70 3) * a (.virt 13762) := by
  have c43527 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.1
  have c43528 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.1
  have c43529 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.1
  have e_703_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_8
  simp only [← c43527, ← c43528, ← c43529] at e_703_8
  have hr := e_703_8
  linear_combination hr

theorem publicBatchWrapper86_f13712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 39) = a (.wire 70 3) * a (.virt 13763) := by
  have c43530 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43531 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43532 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_9
  simp only [← c43530, ← c43531, ← c43532] at e_703_9
  have hr := e_703_9
  linear_combination hr

theorem publicBatchWrapper86_f13713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 43) = a (.wire 70 3) * a (.virt 13764) := by
  have c43533 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43534 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43535 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_10
  simp only [← c43533, ← c43534, ← c43535] at e_703_10
  have hr := e_703_10
  linear_combination hr

theorem publicBatchWrapper86_f13714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 47) = a (.wire 70 3) * a (.virt 13765) := by
  have c43536 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43537 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43538 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_11
  simp only [← c43536, ← c43537, ← c43538] at e_703_11
  have hr := e_703_11
  linear_combination hr

theorem publicBatchWrapper86_f13715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 51) = a (.wire 70 3) * a (.virt 13766) := by
  have c43539 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43540 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43541 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_12
  simp only [← c43539, ← c43540, ← c43541] at e_703_12
  have hr := e_703_12
  linear_combination hr

theorem publicBatchWrapper86_f13716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 55) = a (.wire 70 3) * a (.virt 13767) := by
  have c43542 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43543 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43544 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_13
  simp only [← c43542, ← c43543, ← c43544] at e_703_13
  have hr := e_703_13
  linear_combination hr

theorem publicBatchWrapper86_f13717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 59) = a (.wire 70 3) * a (.virt 13768) := by
  have c43545 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43546 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43547 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_14
  simp only [← c43545, ← c43546, ← c43547] at e_703_14
  have hr := e_703_14
  linear_combination hr

theorem publicBatchWrapper86_f13718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 63) = a (.wire 70 3) * a (.virt 13769) := by
  have c43548 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43549 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43550 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_15
  simp only [← c43548, ← c43549, ← c43550] at e_703_15
  have hr := e_703_15
  linear_combination hr

theorem publicBatchWrapper86_f13719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 67) = a (.wire 70 39) * a (.virt 13810) := by
  have c43551 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43552 := (publicBatchWrapper86_copies1361 a h).1
  have c43553 := (publicBatchWrapper86_copies1361 a h).2.1
  have e_703_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_16
  simp only [← c43551, ← c43552, ← c43553] at e_703_16
  have hr := e_703_16
  linear_combination hr

theorem publicBatchWrapper86_f13720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 71) = a (.wire 70 39) * a (.virt 13811) := by
  have c43554 := (publicBatchWrapper86_copies1361 a h).2.2.1
  have c43555 := (publicBatchWrapper86_copies1361 a h).2.2.2.1
  have c43556 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.1
  have e_703_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_17
  simp only [← c43554, ← c43555, ← c43556] at e_703_17
  have hr := e_703_17
  linear_combination hr

theorem publicBatchWrapper86_f13721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 75) = a (.wire 70 39) * a (.virt 13812) := by
  have c43557 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.1
  have c43558 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.1
  have c43559 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.1
  have e_703_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_18
  simp only [← c43557, ← c43558, ← c43559] at e_703_18
  have hr := e_703_18
  linear_combination hr

theorem publicBatchWrapper86_f13722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 79) = a (.wire 70 39) * a (.virt 13813) := by
  have c43560 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.1
  have c43561 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.1
  have c43562 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_703_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_19
  simp only [← c43560, ← c43561, ← c43562] at e_703_19
  have hr := e_703_19
  linear_combination hr

theorem publicBatchWrapper86_f13723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 3) = a (.wire 70 39) * a (.virt 13814) := by
  have c43563 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43564 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43565 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_0
  simp only [← c43563, ← c43564, ← c43565] at e_704_0
  have hr := e_704_0
  linear_combination hr

theorem publicBatchWrapper86_f13724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 7) = a (.wire 70 39) * a (.virt 13815) := by
  have c43566 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43567 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43568 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_1
  simp only [← c43566, ← c43567, ← c43568] at e_704_1
  have hr := e_704_1
  linear_combination hr

theorem publicBatchWrapper86_f13725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 11) = a (.wire 70 39) * a (.virt 13816) := by
  have c43569 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43570 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43571 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_2
  simp only [← c43569, ← c43570, ← c43571] at e_704_2
  have hr := e_704_2
  linear_combination hr

theorem publicBatchWrapper86_f13726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 15) = a (.wire 70 39) * a (.virt 13817) := by
  have c43572 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43573 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43574 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_3
  simp only [← c43572, ← c43573, ← c43574] at e_704_3
  have hr := e_704_3
  linear_combination hr

theorem publicBatchWrapper86_f13727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 19) = a (.wire 70 39) * a (.virt 13818) := by
  have c43575 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43576 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43577 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_4
  simp only [← c43575, ← c43576, ← c43577] at e_704_4
  have hr := e_704_4
  linear_combination hr

theorem publicBatchWrapper86_f13728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 23) = a (.wire 70 39) * a (.virt 13819) := by
  have c43578 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43579 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43580 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_5
  simp only [← c43578, ← c43579, ← c43580] at e_704_5
  have hr := e_704_5
  linear_combination hr

theorem publicBatchWrapper86_f13729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 27) = a (.wire 70 39) * a (.virt 13820) := by
  have c43581 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43582 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43583 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_704_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_6
  simp only [← c43581, ← c43582, ← c43583] at e_704_6
  have hr := e_704_6
  linear_combination hr

theorem publicBatchWrapper86_f13730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 31) = a (.wire 70 39) * a (.virt 13821) := by
  have c43584 := (publicBatchWrapper86_copies1362 a h).1
  have c43585 := (publicBatchWrapper86_copies1362 a h).2.1
  have c43586 := (publicBatchWrapper86_copies1362 a h).2.2.1
  have e_704_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_7
  simp only [← c43584, ← c43585, ← c43586] at e_704_7
  have hr := e_704_7
  linear_combination hr

theorem publicBatchWrapper86_f13731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 35) = a (.wire 70 39) * a (.virt 13822) := by
  have c43587 := (publicBatchWrapper86_copies1362 a h).2.2.2.1
  have c43588 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.1
  have c43589 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.1
  have e_704_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_8
  simp only [← c43587, ← c43588, ← c43589] at e_704_8
  have hr := e_704_8
  linear_combination hr

theorem publicBatchWrapper86_f13732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 39) = a (.wire 70 39) * a (.virt 13823) := by
  have c43590 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.1
  have c43591 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.1
  have c43592 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.1
  have e_704_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_9
  simp only [← c43590, ← c43591, ← c43592] at e_704_9
  have hr := e_704_9
  linear_combination hr

theorem publicBatchWrapper86_f13733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 43) = a (.wire 70 39) * a (.virt 13824) := by
  have c43593 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.1
  have c43594 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43595 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_10
  simp only [← c43593, ← c43594, ← c43595] at e_704_10
  have hr := e_704_10
  linear_combination hr

theorem publicBatchWrapper86_f13734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 47) = a (.wire 70 39) * a (.virt 13825) := by
  have c43596 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43597 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43598 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_11
  simp only [← c43596, ← c43597, ← c43598] at e_704_11
  have hr := e_704_11
  linear_combination hr

theorem publicBatchWrapper86_f13735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 51) = a (.wire 70 39) * a (.virt 13826) := by
  have c43599 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43600 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43601 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_12
  simp only [← c43599, ← c43600, ← c43601] at e_704_12
  have hr := e_704_12
  linear_combination hr

theorem publicBatchWrapper86_f13736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 55) = a (.wire 70 39) * a (.virt 13827) := by
  have c43602 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43603 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43604 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_13
  simp only [← c43602, ← c43603, ← c43604] at e_704_13
  have hr := e_704_13
  linear_combination hr

theorem publicBatchWrapper86_f13737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 59) = a (.wire 70 39) * a (.virt 13828) := by
  have c43605 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43606 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43607 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_14
  simp only [← c43605, ← c43606, ← c43607] at e_704_14
  have hr := e_704_14
  linear_combination hr

theorem publicBatchWrapper86_f13738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 63) = a (.wire 70 39) * a (.virt 13829) := by
  have c43608 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43609 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43610 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_15
  simp only [← c43608, ← c43609, ← c43610] at e_704_15
  have hr := e_704_15
  linear_combination hr

theorem publicBatchWrapper86_f13739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 67) = a (.wire 70 39) * a (.virt 13830) := by
  have c43611 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43612 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43613 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_16
  simp only [← c43611, ← c43612, ← c43613] at e_704_16
  have hr := e_704_16
  linear_combination hr

theorem publicBatchWrapper86_f13740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 71) = a (.wire 70 39) * a (.virt 13831) := by
  have c43614 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43615 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43616 := (publicBatchWrapper86_copies1363 a h).1
  have e_704_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_17
  simp only [← c43614, ← c43615, ← c43616] at e_704_17
  have hr := e_704_17
  linear_combination hr

theorem publicBatchWrapper86_f13741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 75) = a (.wire 70 39) * a (.virt 13832) := by
  have c43617 := (publicBatchWrapper86_copies1363 a h).2.1
  have c43618 := (publicBatchWrapper86_copies1363 a h).2.2.1
  have c43619 := (publicBatchWrapper86_copies1363 a h).2.2.2.1
  have e_704_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_18
  simp only [← c43617, ← c43618, ← c43619] at e_704_18
  have hr := e_704_18
  linear_combination hr

theorem publicBatchWrapper86_f13742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 79) = a (.wire 70 39) * a (.virt 13833) := by
  have c43620 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.1
  have c43621 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.1
  have c43622 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.1
  have e_704_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_19
  simp only [← c43620, ← c43621, ← c43622] at e_704_19
  have hr := e_704_19
  linear_combination hr

theorem publicBatchWrapper86_f13743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 3) = a (.wire 70 39) * a (.virt 13834) := by
  have c43623 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.1
  have c43624 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.1
  have c43625 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.1
  have e_705_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_0
  simp only [← c43623, ← c43624, ← c43625] at e_705_0
  have hr := e_705_0
  linear_combination hr

theorem publicBatchWrapper86_f13744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 7) = a (.wire 70 39) * a (.virt 13835) := by
  have c43626 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43627 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43628 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_1
  simp only [← c43626, ← c43627, ← c43628] at e_705_1
  have hr := e_705_1
  linear_combination hr

theorem publicBatchWrapper86_f13745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 11) = a (.wire 70 39) * a (.virt 13836) := by
  have c43629 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43630 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43631 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_2
  simp only [← c43629, ← c43630, ← c43631] at e_705_2
  have hr := e_705_2
  linear_combination hr

theorem publicBatchWrapper86_f13746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 15) = a (.wire 70 39) * a (.virt 13837) := by
  have c43632 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43633 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43634 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_3
  simp only [← c43632, ← c43633, ← c43634] at e_705_3
  have hr := e_705_3
  linear_combination hr

theorem publicBatchWrapper86_f13747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 19) = a (.wire 70 39) * a (.virt 13838) := by
  have c43635 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43636 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43637 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_4
  simp only [← c43635, ← c43636, ← c43637] at e_705_4
  have hr := e_705_4
  linear_combination hr

theorem publicBatchWrapper86_f13748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 23) = a (.wire 70 39) * a (.virt 13839) := by
  have c43638 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43639 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43640 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_5
  simp only [← c43638, ← c43639, ← c43640] at e_705_5
  have hr := e_705_5
  linear_combination hr

theorem publicBatchWrapper86_f13749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 27) = a (.wire 70 39) * a (.virt 13840) := by
  have c43641 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43642 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43643 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_6
  simp only [← c43641, ← c43642, ← c43643] at e_705_6
  have hr := e_705_6
  linear_combination hr

theorem publicBatchWrapper86_f13750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 31) = a (.wire 70 39) * a (.virt 13841) := by
  have c43644 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43645 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43646 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_7
  simp only [← c43644, ← c43645, ← c43646] at e_705_7
  have hr := e_705_7
  linear_combination hr

theorem publicBatchWrapper86_f13751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 35) = a (.wire 70 39) * a (.virt 13842) := by
  have c43647 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43648 := (publicBatchWrapper86_copies1364 a h).1
  have c43649 := (publicBatchWrapper86_copies1364 a h).2.1
  have e_705_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_8
  simp only [← c43647, ← c43648, ← c43649] at e_705_8
  have hr := e_705_8
  linear_combination hr

theorem publicBatchWrapper86_f13752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 39) = a (.wire 70 39) * a (.virt 13843) := by
  have c43650 := (publicBatchWrapper86_copies1364 a h).2.2.1
  have c43651 := (publicBatchWrapper86_copies1364 a h).2.2.2.1
  have c43652 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.1
  have e_705_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_9
  simp only [← c43650, ← c43651, ← c43652] at e_705_9
  have hr := e_705_9
  linear_combination hr

theorem publicBatchWrapper86_f13753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 43) = a (.wire 70 39) * a (.virt 13844) := by
  have c43653 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.1
  have c43654 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.1
  have c43655 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.1
  have e_705_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_10
  simp only [← c43653, ← c43654, ← c43655] at e_705_10
  have hr := e_705_10
  linear_combination hr

theorem publicBatchWrapper86_f13754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 47) = a (.wire 70 39) * a (.virt 13845) := by
  have c43656 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.1
  have c43657 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.1
  have c43658 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_705_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_11
  simp only [← c43656, ← c43657, ← c43658] at e_705_11
  have hr := e_705_11
  linear_combination hr

theorem publicBatchWrapper86_f13755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 51) = a (.wire 70 39) * a (.virt 13846) := by
  have c43659 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43660 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43661 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_12
  simp only [← c43659, ← c43660, ← c43661] at e_705_12
  have hr := e_705_12
  linear_combination hr

theorem publicBatchWrapper86_f13756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 55) = a (.wire 70 39) * a (.virt 13847) := by
  have c43662 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43663 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43664 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_13
  simp only [← c43662, ← c43663, ← c43664] at e_705_13
  have hr := e_705_13
  linear_combination hr

theorem publicBatchWrapper86_f13757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 59) = a (.wire 70 39) * a (.virt 13848) := by
  have c43665 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43666 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43667 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_14
  simp only [← c43665, ← c43666, ← c43667] at e_705_14
  have hr := e_705_14
  linear_combination hr

theorem publicBatchWrapper86_f13758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 63) = a (.wire 70 39) * a (.virt 13849) := by
  have c43668 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43669 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43670 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_15
  simp only [← c43668, ← c43669, ← c43670] at e_705_15
  have hr := e_705_15
  linear_combination hr

theorem publicBatchWrapper86_f13759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 67) = a (.wire 70 39) * a (.virt 13850) := by
  have c43671 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43672 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43673 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_16
  simp only [← c43671, ← c43672, ← c43673] at e_705_16
  have hr := e_705_16
  linear_combination hr

theorem publicBatchWrapper86_f13760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 71) = a (.wire 70 39) * a (.virt 13851) := by
  have c43674 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43675 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43676 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_17
  simp only [← c43674, ← c43675, ← c43676] at e_705_17
  have hr := e_705_17
  linear_combination hr

theorem publicBatchWrapper86_f13761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 75) = a (.wire 70 39) * a (.virt 13852) := by
  have c43677 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43678 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43679 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_705_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_18
  simp only [← c43677, ← c43678, ← c43679] at e_705_18
  have hr := e_705_18
  linear_combination hr

theorem publicBatchWrapper86_f13762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 79) = a (.wire 70 39) * a (.virt 13853) := by
  have c43680 := (publicBatchWrapper86_copies1365 a h).1
  have c43681 := (publicBatchWrapper86_copies1365 a h).2.1
  have c43682 := (publicBatchWrapper86_copies1365 a h).2.2.1
  have e_705_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_19
  simp only [← c43680, ← c43681, ← c43682] at e_705_19
  have hr := e_705_19
  linear_combination hr

theorem publicBatchWrapper86_f13763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 3) = a (.wire 70 39) * a (.virt 13854) := by
  have c43683 := (publicBatchWrapper86_copies1365 a h).2.2.2.1
  have c43684 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.1
  have c43685 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.1
  have e_706_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_0
  simp only [← c43683, ← c43684, ← c43685] at e_706_0
  have hr := e_706_0
  linear_combination hr

theorem publicBatchWrapper86_f13764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 7) = a (.wire 70 39) * a (.virt 13855) := by
  have c43686 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.1
  have c43687 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.1
  have c43688 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.1
  have e_706_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_1
  simp only [← c43686, ← c43687, ← c43688] at e_706_1
  have hr := e_706_1
  linear_combination hr

theorem publicBatchWrapper86_f13765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 11) = a (.wire 70 39) * a (.virt 13856) := by
  have c43689 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.1
  have c43690 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43691 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_2
  simp only [← c43689, ← c43690, ← c43691] at e_706_2
  have hr := e_706_2
  linear_combination hr

theorem publicBatchWrapper86_f13766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 15) = a (.wire 70 39) * a (.virt 13857) := by
  have c43692 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43693 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43694 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_3
  simp only [← c43692, ← c43693, ← c43694] at e_706_3
  have hr := e_706_3
  linear_combination hr

theorem publicBatchWrapper86_f13767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 19) = a (.wire 70 39) * a (.virt 13858) := by
  have c43695 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43696 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43697 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_4
  simp only [← c43695, ← c43696, ← c43697] at e_706_4
  have hr := e_706_4
  linear_combination hr

theorem publicBatchWrapper86_f13768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 23) = a (.wire 70 39) * a (.virt 13859) := by
  have c43698 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43699 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43700 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_5
  simp only [← c43698, ← c43699, ← c43700] at e_706_5
  have hr := e_706_5
  linear_combination hr

theorem publicBatchWrapper86_f13769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 27) = a (.wire 70 39) * a (.virt 13860) := by
  have c43701 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43702 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43703 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_6
  simp only [← c43701, ← c43702, ← c43703] at e_706_6
  have hr := e_706_6
  linear_combination hr

theorem publicBatchWrapper86_f13770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 31) = a (.wire 70 39) * a (.virt 13861) := by
  have c43704 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43705 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43706 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_7
  simp only [← c43704, ← c43705, ← c43706] at e_706_7
  have hr := e_706_7
  linear_combination hr

theorem publicBatchWrapper86_f13771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 35) = a (.wire 70 39) * a (.virt 13862) := by
  have c43707 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43708 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43709 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_8
  simp only [← c43707, ← c43708, ← c43709] at e_706_8
  have hr := e_706_8
  linear_combination hr

theorem publicBatchWrapper86_f13772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 39) = a (.wire 70 39) * a (.virt 13863) := by
  have c43710 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43711 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43712 := (publicBatchWrapper86_copies1366 a h).1
  have e_706_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_9
  simp only [← c43710, ← c43711, ← c43712] at e_706_9
  have hr := e_706_9
  linear_combination hr

theorem publicBatchWrapper86_f13773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 43) = a (.wire 70 39) * a (.virt 13864) := by
  have c43713 := (publicBatchWrapper86_copies1366 a h).2.1
  have c43714 := (publicBatchWrapper86_copies1366 a h).2.2.1
  have c43715 := (publicBatchWrapper86_copies1366 a h).2.2.2.1
  have e_706_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_10
  simp only [← c43713, ← c43714, ← c43715] at e_706_10
  have hr := e_706_10
  linear_combination hr

theorem publicBatchWrapper86_f13774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 47) = a (.wire 70 39) * a (.virt 13865) := by
  have c43716 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.1
  have c43717 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.1
  have c43718 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.1
  have e_706_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_11
  simp only [← c43716, ← c43717, ← c43718] at e_706_11
  have hr := e_706_11
  linear_combination hr

theorem publicBatchWrapper86_f13775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 51) = a (.wire 70 39) * a (.virt 13866) := by
  have c43719 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.1
  have c43720 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.1
  have c43721 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.1
  have e_706_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_12
  simp only [← c43719, ← c43720, ← c43721] at e_706_12
  have hr := e_706_12
  linear_combination hr

theorem publicBatchWrapper86_f13776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 55) = a (.wire 70 39) * a (.virt 13867) := by
  have c43722 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43723 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43724 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_13
  simp only [← c43722, ← c43723, ← c43724] at e_706_13
  have hr := e_706_13
  linear_combination hr

theorem publicBatchWrapper86_f13777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 59) = a (.wire 70 39) * a (.virt 13868) := by
  have c43725 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43726 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43727 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_14
  simp only [← c43725, ← c43726, ← c43727] at e_706_14
  have hr := e_706_14
  linear_combination hr

theorem publicBatchWrapper86_f13778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 63) = a (.wire 70 39) * a (.virt 13869) := by
  have c43728 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43729 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43730 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_15
  simp only [← c43728, ← c43729, ← c43730] at e_706_15
  have hr := e_706_15
  linear_combination hr

theorem publicBatchWrapper86_f13779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 67) = a (.wire 70 39) * a (.virt 13870) := by
  have c43731 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43732 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43733 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_16
  simp only [← c43731, ← c43732, ← c43733] at e_706_16
  have hr := e_706_16
  linear_combination hr

theorem publicBatchWrapper86_f13780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 71) = a (.wire 70 39) * a (.virt 13871) := by
  have c43734 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43735 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43736 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_17
  simp only [← c43734, ← c43735, ← c43736] at e_706_17
  have hr := e_706_17
  linear_combination hr

theorem publicBatchWrapper86_f13781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 75) = a (.wire 70 39) * a (.virt 13872) := by
  have c43737 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43738 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43739 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_18
  simp only [← c43737, ← c43738, ← c43739] at e_706_18
  have hr := e_706_18
  linear_combination hr

theorem publicBatchWrapper86_f13782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 79) = a (.wire 70 39) * a (.virt 13873) := by
  have c43740 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43741 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43742 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_19
  simp only [← c43740, ← c43741, ← c43742] at e_706_19
  have hr := e_706_19
  linear_combination hr

theorem publicBatchWrapper86_f13783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 3) = a (.wire 70 39) * a (.virt 13874) := by
  have c43743 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43744 := (publicBatchWrapper86_copies1367 a h).1
  have c43745 := (publicBatchWrapper86_copies1367 a h).2.1
  have e_707_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_0
  simp only [← c43743, ← c43744, ← c43745] at e_707_0
  have hr := e_707_0
  linear_combination hr

theorem publicBatchWrapper86_f13784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 7) = a (.wire 70 39) * a (.virt 13875) := by
  have c43746 := (publicBatchWrapper86_copies1367 a h).2.2.1
  have c43747 := (publicBatchWrapper86_copies1367 a h).2.2.2.1
  have c43748 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.1
  have e_707_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_1
  simp only [← c43746, ← c43747, ← c43748] at e_707_1
  have hr := e_707_1
  linear_combination hr

theorem publicBatchWrapper86_f13785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 11) = a (.wire 70 39) * a (.virt 13876) := by
  have c43749 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.1
  have c43750 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.1
  have c43751 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.1
  have e_707_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_2
  simp only [← c43749, ← c43750, ← c43751] at e_707_2
  have hr := e_707_2
  linear_combination hr

theorem publicBatchWrapper86_f13786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 15) = a (.wire 70 39) * a (.virt 13877) := by
  have c43752 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.1
  have c43753 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.1
  have c43754 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_707_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_3
  simp only [← c43752, ← c43753, ← c43754] at e_707_3
  have hr := e_707_3
  linear_combination hr

theorem publicBatchWrapper86_f13787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 19) = a (.wire 70 39) * a (.virt 13878) := by
  have c43755 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43756 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43757 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_4
  simp only [← c43755, ← c43756, ← c43757] at e_707_4
  have hr := e_707_4
  linear_combination hr

theorem publicBatchWrapper86_f13788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 23) = a (.wire 70 39) * a (.virt 13879) := by
  have c43758 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43759 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43760 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_5
  simp only [← c43758, ← c43759, ← c43760] at e_707_5
  have hr := e_707_5
  linear_combination hr

theorem publicBatchWrapper86_f13789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 27) = a (.wire 70 39) * a (.virt 13880) := by
  have c43761 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43762 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43763 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_6
  simp only [← c43761, ← c43762, ← c43763] at e_707_6
  have hr := e_707_6
  linear_combination hr

theorem publicBatchWrapper86_f13790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 31) = a (.wire 70 39) * a (.virt 13881) := by
  have c43764 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43765 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43766 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_7
  simp only [← c43764, ← c43765, ← c43766] at e_707_7
  have hr := e_707_7
  linear_combination hr

theorem publicBatchWrapper86_f13791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 35) = a (.wire 70 39) * a (.virt 13882) := by
  have c43767 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43768 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43769 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_8
  simp only [← c43767, ← c43768, ← c43769] at e_707_8
  have hr := e_707_8
  linear_combination hr

theorem publicBatchWrapper86_f13792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 39) = a (.wire 70 39) * a (.virt 13883) := by
  have c43770 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43771 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43772 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_9
  simp only [← c43770, ← c43771, ← c43772] at e_707_9
  have hr := e_707_9
  linear_combination hr

theorem publicBatchWrapper86_f13793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 43) = a (.wire 70 39) * a (.virt 13884) := by
  have c43773 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43774 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43775 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_707_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_10
  simp only [← c43773, ← c43774, ← c43775] at e_707_10
  have hr := e_707_10
  linear_combination hr

theorem publicBatchWrapper86_f13794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 47) = a (.wire 70 39) * a (.virt 13885) := by
  have c43776 := (publicBatchWrapper86_copies1368 a h).1
  have c43777 := (publicBatchWrapper86_copies1368 a h).2.1
  have c43778 := (publicBatchWrapper86_copies1368 a h).2.2.1
  have e_707_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_11
  simp only [← c43776, ← c43777, ← c43778] at e_707_11
  have hr := e_707_11
  linear_combination hr

theorem publicBatchWrapper86_f13795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 51) = a (.wire 70 39) * a (.virt 13886) := by
  have c43779 := (publicBatchWrapper86_copies1368 a h).2.2.2.1
  have c43780 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.1
  have c43781 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.1
  have e_707_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_12
  simp only [← c43779, ← c43780, ← c43781] at e_707_12
  have hr := e_707_12
  linear_combination hr

theorem publicBatchWrapper86_f13796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 55) = a (.wire 70 39) * a (.virt 13887) := by
  have c43782 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.1
  have c43783 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.1
  have c43784 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.1
  have e_707_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_13
  simp only [← c43782, ← c43783, ← c43784] at e_707_13
  have hr := e_707_13
  linear_combination hr

theorem publicBatchWrapper86_f13797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 59) = a (.wire 70 39) * a (.virt 13888) := by
  have c43785 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.1
  have c43786 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43787 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_14
  simp only [← c43785, ← c43786, ← c43787] at e_707_14
  have hr := e_707_14
  linear_combination hr

theorem publicBatchWrapper86_f13798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 63) = a (.wire 70 39) * a (.virt 13889) := by
  have c43788 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43789 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43790 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_15
  simp only [← c43788, ← c43789, ← c43790] at e_707_15
  have hr := e_707_15
  linear_combination hr

theorem publicBatchWrapper86_f13799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 67) = a (.wire 70 39) * a (.virt 13890) := by
  have c43791 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43792 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43793 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_16
  simp only [← c43791, ← c43792, ← c43793] at e_707_16
  have hr := e_707_16
  linear_combination hr

theorem publicBatchWrapper86_f13800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 71) = a (.wire 70 39) * a (.virt 13891) := by
  have c43794 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43795 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43796 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_17
  simp only [← c43794, ← c43795, ← c43796] at e_707_17
  have hr := e_707_17
  linear_combination hr

theorem publicBatchWrapper86_f13801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 75) = a (.wire 70 39) * a (.virt 13892) := by
  have c43797 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43798 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43799 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_18
  simp only [← c43797, ← c43798, ← c43799] at e_707_18
  have hr := e_707_18
  linear_combination hr

theorem publicBatchWrapper86_f13802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 79) = a (.wire 70 39) * a (.virt 13893) := by
  have c43800 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43801 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43802 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_19
  simp only [← c43800, ← c43801, ← c43802] at e_707_19
  have hr := e_707_19
  linear_combination hr

theorem publicBatchWrapper86_f13803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 3) = a (.wire 70 39) * a (.virt 13894) := by
  have c43803 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43804 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43805 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_0
  simp only [← c43803, ← c43804, ← c43805] at e_708_0
  have hr := e_708_0
  linear_combination hr

theorem publicBatchWrapper86_f13804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 7) = a (.wire 70 39) * a (.virt 13895) := by
  have c43806 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43807 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43808 := (publicBatchWrapper86_copies1369 a h).1
  have e_708_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_1
  simp only [← c43806, ← c43807, ← c43808] at e_708_1
  have hr := e_708_1
  linear_combination hr

theorem publicBatchWrapper86_f13805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 11) = a (.wire 70 39) * a (.virt 13896) := by
  have c43809 := (publicBatchWrapper86_copies1369 a h).2.1
  have c43810 := (publicBatchWrapper86_copies1369 a h).2.2.1
  have c43811 := (publicBatchWrapper86_copies1369 a h).2.2.2.1
  have e_708_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_2
  simp only [← c43809, ← c43810, ← c43811] at e_708_2
  have hr := e_708_2
  linear_combination hr

theorem publicBatchWrapper86_f13806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 15) = a (.wire 70 39) * a (.virt 13897) := by
  have c43812 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.1
  have c43813 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.1
  have c43814 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.1
  have e_708_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_3
  simp only [← c43812, ← c43813, ← c43814] at e_708_3
  have hr := e_708_3
  linear_combination hr

theorem publicBatchWrapper86_f13807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 19) = a (.wire 70 39) * a (.virt 13898) := by
  have c43815 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.1
  have c43816 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.1
  have c43817 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.1
  have e_708_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_4
  simp only [← c43815, ← c43816, ← c43817] at e_708_4
  have hr := e_708_4
  linear_combination hr

theorem publicBatchWrapper86_f13808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 23) = a (.wire 70 39) * a (.virt 13899) := by
  have c43818 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43819 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43820 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_5
  simp only [← c43818, ← c43819, ← c43820] at e_708_5
  have hr := e_708_5
  linear_combination hr

theorem publicBatchWrapper86_f13809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 27) = a (.wire 70 39) * a (.virt 13900) := by
  have c43821 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43822 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43823 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_6
  simp only [← c43821, ← c43822, ← c43823] at e_708_6
  have hr := e_708_6
  linear_combination hr

theorem publicBatchWrapper86_f13810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 31) = a (.wire 70 39) * a (.virt 13901) := by
  have c43824 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43825 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43826 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_7
  simp only [← c43824, ← c43825, ← c43826] at e_708_7
  have hr := e_708_7
  linear_combination hr

theorem publicBatchWrapper86_f13811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 35) = a (.wire 70 39) * a (.virt 13902) := by
  have c43827 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43828 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43829 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_8
  simp only [← c43827, ← c43828, ← c43829] at e_708_8
  have hr := e_708_8
  linear_combination hr

theorem publicBatchWrapper86_f13812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 39) = a (.wire 70 39) * a (.virt 13903) := by
  have c43830 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43831 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43832 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_9
  simp only [← c43830, ← c43831, ← c43832] at e_708_9
  have hr := e_708_9
  linear_combination hr

theorem publicBatchWrapper86_f13813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 43) = a (.wire 70 39) * a (.virt 13904) := by
  have c43833 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43834 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43835 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_10
  simp only [← c43833, ← c43834, ← c43835] at e_708_10
  have hr := e_708_10
  linear_combination hr

theorem publicBatchWrapper86_f13814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 47) = a (.wire 70 39) * a (.virt 13905) := by
  have c43836 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43837 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43838 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_11
  simp only [← c43836, ← c43837, ← c43838] at e_708_11
  have hr := e_708_11
  linear_combination hr

theorem publicBatchWrapper86_f13815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 51) = a (.wire 70 39) * a (.virt 13906) := by
  have c43839 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43840 := (publicBatchWrapper86_copies1370 a h).1
  have c43841 := (publicBatchWrapper86_copies1370 a h).2.1
  have e_708_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_12
  simp only [← c43839, ← c43840, ← c43841] at e_708_12
  have hr := e_708_12
  linear_combination hr

theorem publicBatchWrapper86_f13816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 55) = a (.wire 70 39) * a (.virt 13907) := by
  have c43842 := (publicBatchWrapper86_copies1370 a h).2.2.1
  have c43843 := (publicBatchWrapper86_copies1370 a h).2.2.2.1
  have c43844 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.1
  have e_708_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_13
  simp only [← c43842, ← c43843, ← c43844] at e_708_13
  have hr := e_708_13
  linear_combination hr

theorem publicBatchWrapper86_f13817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 59) = a (.wire 70 39) * a (.virt 13908) := by
  have c43845 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.1
  have c43846 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.1
  have c43847 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.1
  have e_708_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_14
  simp only [← c43845, ← c43846, ← c43847] at e_708_14
  have hr := e_708_14
  linear_combination hr

theorem publicBatchWrapper86_f13818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 63) = a (.wire 70 39) * a (.virt 13909) := by
  have c43848 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.1
  have c43849 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.1
  have c43850 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_708_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_15
  simp only [← c43848, ← c43849, ← c43850] at e_708_15
  have hr := e_708_15
  linear_combination hr

theorem publicBatchWrapper86_f13819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 67) = a (.wire 70 39) * a (.virt 13910) := by
  have c43851 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43852 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43853 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_16
  simp only [← c43851, ← c43852, ← c43853] at e_708_16
  have hr := e_708_16
  linear_combination hr

theorem publicBatchWrapper86_f13820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 71) = a (.wire 70 39) * a (.virt 13911) := by
  have c43854 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43855 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43856 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_17
  simp only [← c43854, ← c43855, ← c43856] at e_708_17
  have hr := e_708_17
  linear_combination hr

theorem publicBatchWrapper86_f13821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 75) = a (.wire 70 39) * a (.virt 13912) := by
  have c43857 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43858 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43859 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_18
  simp only [← c43857, ← c43858, ← c43859] at e_708_18
  have hr := e_708_18
  linear_combination hr

theorem publicBatchWrapper86_f13822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 79) = a (.wire 70 39) * a (.virt 13913) := by
  have c43860 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43861 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43862 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_19
  simp only [← c43860, ← c43861, ← c43862] at e_708_19
  have hr := e_708_19
  linear_combination hr

theorem publicBatchWrapper86_f13823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 3) = a (.wire 70 39) * a (.virt 13914) := by
  have c43863 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43864 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43865 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_0
  simp only [← c43863, ← c43864, ← c43865] at e_709_0
  have hr := e_709_0
  linear_combination hr

theorem publicBatchWrapper86_f13824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 7) = a (.wire 70 39) * a (.virt 13915) := by
  have c43866 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43867 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43868 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_1
  simp only [← c43866, ← c43867, ← c43868] at e_709_1
  have hr := e_709_1
  linear_combination hr

theorem publicBatchWrapper86_f13825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 11) = a (.wire 70 39) * a (.virt 13916) := by
  have c43869 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43870 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43871 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_709_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_2
  simp only [← c43869, ← c43870, ← c43871] at e_709_2
  have hr := e_709_2
  linear_combination hr

theorem publicBatchWrapper86_f13826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 15) = a (.wire 70 39) * a (.virt 13917) := by
  have c43872 := (publicBatchWrapper86_copies1371 a h).1
  have c43873 := (publicBatchWrapper86_copies1371 a h).2.1
  have c43874 := (publicBatchWrapper86_copies1371 a h).2.2.1
  have e_709_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_3
  simp only [← c43872, ← c43873, ← c43874] at e_709_3
  have hr := e_709_3
  linear_combination hr

theorem publicBatchWrapper86_f13827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 19) = a (.wire 70 39) * a (.virt 13918) := by
  have c43875 := (publicBatchWrapper86_copies1371 a h).2.2.2.1
  have c43876 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.1
  have c43877 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.1
  have e_709_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_4
  simp only [← c43875, ← c43876, ← c43877] at e_709_4
  have hr := e_709_4
  linear_combination hr

theorem publicBatchWrapper86_f13828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 23) = a (.wire 70 39) * a (.virt 13919) := by
  have c43878 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.1
  have c43879 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.1
  have c43880 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.1
  have e_709_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_5
  simp only [← c43878, ← c43879, ← c43880] at e_709_5
  have hr := e_709_5
  linear_combination hr

theorem publicBatchWrapper86_f13829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 27) = a (.wire 70 39) * a (.virt 13920) := by
  have c43881 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.1
  have c43882 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43883 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_6
  simp only [← c43881, ← c43882, ← c43883] at e_709_6
  have hr := e_709_6
  linear_combination hr

theorem publicBatchWrapper86_f13830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 31) = a (.wire 70 39) * a (.virt 13921) := by
  have c43884 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43885 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43886 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_7
  simp only [← c43884, ← c43885, ← c43886] at e_709_7
  have hr := e_709_7
  linear_combination hr

theorem publicBatchWrapper86_f13831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 35) = a (.wire 70 39) * a (.virt 13922) := by
  have c43887 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43888 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43889 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_8
  simp only [← c43887, ← c43888, ← c43889] at e_709_8
  have hr := e_709_8
  linear_combination hr

theorem publicBatchWrapper86_f13832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 39) = a (.wire 70 39) * a (.virt 13923) := by
  have c43890 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43891 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43892 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_9
  simp only [← c43890, ← c43891, ← c43892] at e_709_9
  have hr := e_709_9
  linear_combination hr

theorem publicBatchWrapper86_f13833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 43) = a (.wire 70 39) * a (.virt 13924) := by
  have c43893 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43894 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43895 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_10
  simp only [← c43893, ← c43894, ← c43895] at e_709_10
  have hr := e_709_10
  linear_combination hr

theorem publicBatchWrapper86_f13834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 47) = a (.wire 70 39) * a (.virt 13925) := by
  have c43896 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43897 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43898 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_11
  simp only [← c43896, ← c43897, ← c43898] at e_709_11
  have hr := e_709_11
  linear_combination hr

theorem publicBatchWrapper86_f13835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 51) = a (.wire 70 39) * a (.virt 13926) := by
  have c43899 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43900 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43901 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_12
  simp only [← c43899, ← c43900, ← c43901] at e_709_12
  have hr := e_709_12
  linear_combination hr

theorem publicBatchWrapper86_f13836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 55) = a (.wire 70 39) * a (.virt 13927) := by
  have c43902 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43903 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43904 := (publicBatchWrapper86_copies1372 a h).1
  have e_709_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_13
  simp only [← c43902, ← c43903, ← c43904] at e_709_13
  have hr := e_709_13
  linear_combination hr

theorem publicBatchWrapper86_f13837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 59) = a (.wire 70 39) * a (.virt 13928) := by
  have c43905 := (publicBatchWrapper86_copies1372 a h).2.1
  have c43906 := (publicBatchWrapper86_copies1372 a h).2.2.1
  have c43907 := (publicBatchWrapper86_copies1372 a h).2.2.2.1
  have e_709_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_14
  simp only [← c43905, ← c43906, ← c43907] at e_709_14
  have hr := e_709_14
  linear_combination hr

theorem publicBatchWrapper86_f13838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 63) = a (.wire 70 39) * a (.virt 13929) := by
  have c43908 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.1
  have c43909 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.1
  have c43910 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.1
  have e_709_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_15
  simp only [← c43908, ← c43909, ← c43910] at e_709_15
  have hr := e_709_15
  linear_combination hr

theorem publicBatchWrapper86_f13839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 67) = a (.wire 70 39) * a (.virt 13930) := by
  have c43911 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.1
  have c43912 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.1
  have c43913 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.1
  have e_709_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_16
  simp only [← c43911, ← c43912, ← c43913] at e_709_16
  have hr := e_709_16
  linear_combination hr

theorem publicBatchWrapper86_f13840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 71) = a (.wire 70 39) * a (.virt 13931) := by
  have c43914 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43915 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43916 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_17
  simp only [← c43914, ← c43915, ← c43916] at e_709_17
  have hr := e_709_17
  linear_combination hr

theorem publicBatchWrapper86_f13841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 75) = a (.wire 70 39) * a (.virt 13932) := by
  have c43917 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43918 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43919 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_18
  simp only [← c43917, ← c43918, ← c43919] at e_709_18
  have hr := e_709_18
  linear_combination hr

theorem publicBatchWrapper86_f13842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 79) = a (.wire 70 39) * a (.virt 13933) := by
  have c43920 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43921 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43922 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_19
  simp only [← c43920, ← c43921, ← c43922] at e_709_19
  have hr := e_709_19
  linear_combination hr

theorem publicBatchWrapper86_f13843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 3) = a (.wire 70 39) * a (.virt 13934) := by
  have c43923 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43924 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43925 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_0
  simp only [← c43923, ← c43924, ← c43925] at e_710_0
  have hr := e_710_0
  linear_combination hr

theorem publicBatchWrapper86_f13844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 7) = a (.wire 70 39) * a (.virt 13935) := by
  have c43926 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43927 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43928 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_1
  simp only [← c43926, ← c43927, ← c43928] at e_710_1
  have hr := e_710_1
  linear_combination hr

theorem publicBatchWrapper86_f13845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 11) = a (.wire 70 39) * a (.virt 13936) := by
  have c43929 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43930 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43931 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_2
  simp only [← c43929, ← c43930, ← c43931] at e_710_2
  have hr := e_710_2
  linear_combination hr

theorem publicBatchWrapper86_f13846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 15) = a (.wire 70 39) * a (.virt 13937) := by
  have c43932 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43933 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43934 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_3
  simp only [← c43932, ← c43933, ← c43934] at e_710_3
  have hr := e_710_3
  linear_combination hr

theorem publicBatchWrapper86_f13847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 19) = a (.wire 70 39) * a (.virt 13938) := by
  have c43935 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43936 := (publicBatchWrapper86_copies1373 a h).1
  have c43937 := (publicBatchWrapper86_copies1373 a h).2.1
  have e_710_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_4
  simp only [← c43935, ← c43936, ← c43937] at e_710_4
  have hr := e_710_4
  linear_combination hr

theorem publicBatchWrapper86_f13848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 23) = a (.wire 70 39) * a (.virt 13939) := by
  have c43938 := (publicBatchWrapper86_copies1373 a h).2.2.1
  have c43939 := (publicBatchWrapper86_copies1373 a h).2.2.2.1
  have c43940 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.1
  have e_710_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_5
  simp only [← c43938, ← c43939, ← c43940] at e_710_5
  have hr := e_710_5
  linear_combination hr

theorem publicBatchWrapper86_f13849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 27) = a (.wire 70 39) * a (.virt 13940) := by
  have c43941 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.1
  have c43942 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.1
  have c43943 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.1
  have e_710_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_6
  simp only [← c43941, ← c43942, ← c43943] at e_710_6
  have hr := e_710_6
  linear_combination hr

theorem publicBatchWrapper86_f13850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 31) = a (.wire 70 39) * a (.virt 13941) := by
  have c43944 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.1
  have c43945 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.1
  have c43946 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_710_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_7
  simp only [← c43944, ← c43945, ← c43946] at e_710_7
  have hr := e_710_7
  linear_combination hr

theorem publicBatchWrapper86_f13851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 35) = a (.wire 70 39) * a (.virt 13942) := by
  have c43947 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43948 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43949 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_8
  simp only [← c43947, ← c43948, ← c43949] at e_710_8
  have hr := e_710_8
  linear_combination hr

theorem publicBatchWrapper86_f13852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 39) = a (.wire 70 39) * a (.virt 13943) := by
  have c43950 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43951 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43952 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_9
  simp only [← c43950, ← c43951, ← c43952] at e_710_9
  have hr := e_710_9
  linear_combination hr

theorem publicBatchWrapper86_f13853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 43) = a (.wire 70 39) * a (.virt 13944) := by
  have c43953 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43954 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43955 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_10
  simp only [← c43953, ← c43954, ← c43955] at e_710_10
  have hr := e_710_10
  linear_combination hr

theorem publicBatchWrapper86_f13854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 47) = a (.wire 70 39) * a (.virt 13945) := by
  have c43956 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43957 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43958 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_11
  simp only [← c43956, ← c43957, ← c43958] at e_710_11
  have hr := e_710_11
  linear_combination hr

theorem publicBatchWrapper86_f13855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 51) = a (.wire 70 39) * a (.virt 13946) := by
  have c43959 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43960 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43961 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_12
  simp only [← c43959, ← c43960, ← c43961] at e_710_12
  have hr := e_710_12
  linear_combination hr

theorem publicBatchWrapper86_f13856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 55) = a (.wire 70 39) * a (.virt 13947) := by
  have c43962 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43963 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43964 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_13
  simp only [← c43962, ← c43963, ← c43964] at e_710_13
  have hr := e_710_13
  linear_combination hr

theorem publicBatchWrapper86_f13857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 59) = a (.wire 70 39) * a (.virt 13948) := by
  have c43965 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43966 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43967 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_710_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_14
  simp only [← c43965, ← c43966, ← c43967] at e_710_14
  have hr := e_710_14
  linear_combination hr

theorem publicBatchWrapper86_f13858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 63) = a (.wire 70 39) * a (.virt 13949) := by
  have c43968 := (publicBatchWrapper86_copies1374 a h).1
  have c43969 := (publicBatchWrapper86_copies1374 a h).2.1
  have c43970 := (publicBatchWrapper86_copies1374 a h).2.2.1
  have e_710_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_15
  simp only [← c43968, ← c43969, ← c43970] at e_710_15
  have hr := e_710_15
  linear_combination hr

theorem publicBatchWrapper86_f13859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 67) = a (.wire 70 39) * a (.virt 13950) := by
  have c43971 := (publicBatchWrapper86_copies1374 a h).2.2.2.1
  have c43972 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.1
  have c43973 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.1
  have e_710_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_16
  simp only [← c43971, ← c43972, ← c43973] at e_710_16
  have hr := e_710_16
  linear_combination hr

theorem publicBatchWrapper86_f13860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 71) = a (.wire 70 39) * a (.virt 13951) := by
  have c43974 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.1
  have c43975 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.1
  have c43976 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.1
  have e_710_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_17
  simp only [← c43974, ← c43975, ← c43976] at e_710_17
  have hr := e_710_17
  linear_combination hr

theorem publicBatchWrapper86_f13861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 75) = a (.wire 70 39) * a (.virt 13952) := by
  have c43977 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.1
  have c43978 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43979 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_18
  simp only [← c43977, ← c43978, ← c43979] at e_710_18
  have hr := e_710_18
  linear_combination hr

theorem publicBatchWrapper86_f13862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 79) = a (.wire 70 39) * a (.virt 13953) := by
  have c43980 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43981 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43982 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_19
  simp only [← c43980, ← c43981, ← c43982] at e_710_19
  have hr := e_710_19
  linear_combination hr

theorem publicBatchWrapper86_f13863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 3) = a (.wire 70 39) * a (.virt 13954) := by
  have c43983 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43984 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43985 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_0
  simp only [← c43983, ← c43984, ← c43985] at e_711_0
  have hr := e_711_0
  linear_combination hr

theorem publicBatchWrapper86_f13864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 7) = a (.wire 70 39) * a (.virt 13955) := by
  have c43986 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43987 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43988 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_1
  simp only [← c43986, ← c43987, ← c43988] at e_711_1
  have hr := e_711_1
  linear_combination hr

theorem publicBatchWrapper86_f13865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 11) = a (.wire 70 39) * a (.virt 13956) := by
  have c43989 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43990 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43991 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_2
  simp only [← c43989, ← c43990, ← c43991] at e_711_2
  have hr := e_711_2
  linear_combination hr

theorem publicBatchWrapper86_f13866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 15) = a (.wire 70 39) * a (.virt 13957) := by
  have c43992 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43993 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43994 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_3
  simp only [← c43992, ← c43993, ← c43994] at e_711_3
  have hr := e_711_3
  linear_combination hr

theorem publicBatchWrapper86_f13867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 19) = a (.wire 70 39) * a (.virt 13958) := by
  have c43995 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43996 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43997 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_4
  simp only [← c43995, ← c43996, ← c43997] at e_711_4
  have hr := e_711_4
  linear_combination hr

theorem publicBatchWrapper86_f13868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 23) = a (.wire 70 39) * a (.virt 13959) := by
  have c43998 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43999 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44000 := (publicBatchWrapper86_copies1375 a h).1
  have e_711_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_5
  simp only [← c43998, ← c43999, ← c44000] at e_711_5
  have hr := e_711_5
  linear_combination hr

theorem publicBatchWrapper86_f13869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 27) = a (.wire 70 39) * a (.virt 13960) := by
  have c44001 := (publicBatchWrapper86_copies1375 a h).2.1
  have c44002 := (publicBatchWrapper86_copies1375 a h).2.2.1
  have c44003 := (publicBatchWrapper86_copies1375 a h).2.2.2.1
  have e_711_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_6
  simp only [← c44001, ← c44002, ← c44003] at e_711_6
  have hr := e_711_6
  linear_combination hr

theorem publicBatchWrapper86_f13870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 31) = a (.wire 70 39) * a (.virt 13961) := by
  have c44004 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.1
  have c44005 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.1
  have c44006 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.1
  have e_711_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_7
  simp only [← c44004, ← c44005, ← c44006] at e_711_7
  have hr := e_711_7
  linear_combination hr

theorem publicBatchWrapper86_f13871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 35) = a (.wire 70 39) * a (.virt 13962) := by
  have c44007 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.1
  have c44008 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.1
  have c44009 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.1
  have e_711_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_8
  simp only [← c44007, ← c44008, ← c44009] at e_711_8
  have hr := e_711_8
  linear_combination hr

theorem publicBatchWrapper86_f13872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 39) = a (.wire 70 39) * a (.virt 13963) := by
  have c44010 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44011 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44012 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_9
  simp only [← c44010, ← c44011, ← c44012] at e_711_9
  have hr := e_711_9
  linear_combination hr

theorem publicBatchWrapper86_f13873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 43) = a (.wire 70 39) * a (.virt 13964) := by
  have c44013 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44014 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44015 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_10
  simp only [← c44013, ← c44014, ← c44015] at e_711_10
  have hr := e_711_10
  linear_combination hr

theorem publicBatchWrapper86_f13874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 47) = a (.wire 70 39) * a (.virt 13965) := by
  have c44016 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44017 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44018 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_11
  simp only [← c44016, ← c44017, ← c44018] at e_711_11
  have hr := e_711_11
  linear_combination hr

theorem publicBatchWrapper86_f13875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 51) = a (.wire 70 39) * a (.virt 13966) := by
  have c44019 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44020 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44021 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_12
  simp only [← c44019, ← c44020, ← c44021] at e_711_12
  have hr := e_711_12
  linear_combination hr

theorem publicBatchWrapper86_f13876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 55) = a (.wire 70 39) * a (.virt 13967) := by
  have c44022 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44023 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44024 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_13
  simp only [← c44022, ← c44023, ← c44024] at e_711_13
  have hr := e_711_13
  linear_combination hr

theorem publicBatchWrapper86_f13877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 59) = a (.wire 70 39) * a (.virt 13968) := by
  have c44025 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44026 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44027 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_14
  simp only [← c44025, ← c44026, ← c44027] at e_711_14
  have hr := e_711_14
  linear_combination hr

theorem publicBatchWrapper86_f13878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 63) = a (.wire 70 39) * a (.virt 13969) := by
  have c44028 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44029 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44030 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_15
  simp only [← c44028, ← c44029, ← c44030] at e_711_15
  have hr := e_711_15
  linear_combination hr

theorem publicBatchWrapper86_f13879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 67) = a (.wire 70 75) * a (.virt 14010) := by
  have c44031 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44032 := (publicBatchWrapper86_copies1376 a h).1
  have c44033 := (publicBatchWrapper86_copies1376 a h).2.1
  have e_711_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_16
  simp only [← c44031, ← c44032, ← c44033] at e_711_16
  have hr := e_711_16
  linear_combination hr

theorem publicBatchWrapper86_f13880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 71) = a (.wire 70 75) * a (.virt 14011) := by
  have c44034 := (publicBatchWrapper86_copies1376 a h).2.2.1
  have c44035 := (publicBatchWrapper86_copies1376 a h).2.2.2.1
  have c44036 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.1
  have e_711_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_17
  simp only [← c44034, ← c44035, ← c44036] at e_711_17
  have hr := e_711_17
  linear_combination hr

theorem publicBatchWrapper86_f13881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 75) = a (.wire 70 75) * a (.virt 14012) := by
  have c44037 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.1
  have c44038 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.1
  have c44039 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.1
  have e_711_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_18
  simp only [← c44037, ← c44038, ← c44039] at e_711_18
  have hr := e_711_18
  linear_combination hr

theorem publicBatchWrapper86_f13882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 79) = a (.wire 70 75) * a (.virt 14013) := by
  have c44040 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.1
  have c44041 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.1
  have c44042 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_711_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_19
  simp only [← c44040, ← c44041, ← c44042] at e_711_19
  have hr := e_711_19
  linear_combination hr

theorem publicBatchWrapper86_f13883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 3) = a (.wire 70 75) * a (.virt 14014) := by
  have c44043 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44044 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44045 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_0
  simp only [← c44043, ← c44044, ← c44045] at e_712_0
  have hr := e_712_0
  linear_combination hr

theorem publicBatchWrapper86_f13884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 7) = a (.wire 70 75) * a (.virt 14015) := by
  have c44046 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44047 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44048 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_1
  simp only [← c44046, ← c44047, ← c44048] at e_712_1
  have hr := e_712_1
  linear_combination hr

theorem publicBatchWrapper86_f13885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 11) = a (.wire 70 75) * a (.virt 14016) := by
  have c44049 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44050 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44051 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_2
  simp only [← c44049, ← c44050, ← c44051] at e_712_2
  have hr := e_712_2
  linear_combination hr

theorem publicBatchWrapper86_f13886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 15) = a (.wire 70 75) * a (.virt 14017) := by
  have c44052 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44053 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44054 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_3
  simp only [← c44052, ← c44053, ← c44054] at e_712_3
  have hr := e_712_3
  linear_combination hr

theorem publicBatchWrapper86_f13887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 19) = a (.wire 70 75) * a (.virt 14018) := by
  have c44055 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44056 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44057 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_4
  simp only [← c44055, ← c44056, ← c44057] at e_712_4
  have hr := e_712_4
  linear_combination hr

theorem publicBatchWrapper86_f13888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 23) = a (.wire 70 75) * a (.virt 14019) := by
  have c44058 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44059 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44060 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_5
  simp only [← c44058, ← c44059, ← c44060] at e_712_5
  have hr := e_712_5
  linear_combination hr

theorem publicBatchWrapper86_f13889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 27) = a (.wire 70 75) * a (.virt 14020) := by
  have c44061 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44062 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44063 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_712_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_6
  simp only [← c44061, ← c44062, ← c44063] at e_712_6
  have hr := e_712_6
  linear_combination hr

theorem publicBatchWrapper86_f13890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 31) = a (.wire 70 75) * a (.virt 14021) := by
  have c44064 := (publicBatchWrapper86_copies1377 a h).1
  have c44065 := (publicBatchWrapper86_copies1377 a h).2.1
  have c44066 := (publicBatchWrapper86_copies1377 a h).2.2.1
  have e_712_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_7
  simp only [← c44064, ← c44065, ← c44066] at e_712_7
  have hr := e_712_7
  linear_combination hr

theorem publicBatchWrapper86_f13891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 35) = a (.wire 70 75) * a (.virt 14022) := by
  have c44067 := (publicBatchWrapper86_copies1377 a h).2.2.2.1
  have c44068 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.1
  have c44069 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.1
  have e_712_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_8
  simp only [← c44067, ← c44068, ← c44069] at e_712_8
  have hr := e_712_8
  linear_combination hr

theorem publicBatchWrapper86_f13892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 39) = a (.wire 70 75) * a (.virt 14023) := by
  have c44070 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.1
  have c44071 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.1
  have c44072 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.1
  have e_712_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_9
  simp only [← c44070, ← c44071, ← c44072] at e_712_9
  have hr := e_712_9
  linear_combination hr

theorem publicBatchWrapper86_f13893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 43) = a (.wire 70 75) * a (.virt 14024) := by
  have c44073 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.1
  have c44074 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44075 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_10
  simp only [← c44073, ← c44074, ← c44075] at e_712_10
  have hr := e_712_10
  linear_combination hr

theorem publicBatchWrapper86_f13894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 47) = a (.wire 70 75) * a (.virt 14025) := by
  have c44076 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44077 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44078 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_11
  simp only [← c44076, ← c44077, ← c44078] at e_712_11
  have hr := e_712_11
  linear_combination hr

theorem publicBatchWrapper86_f13895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 51) = a (.wire 70 75) * a (.virt 14026) := by
  have c44079 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44080 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44081 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_12
  simp only [← c44079, ← c44080, ← c44081] at e_712_12
  have hr := e_712_12
  linear_combination hr

theorem publicBatchWrapper86_f13896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 55) = a (.wire 70 75) * a (.virt 14027) := by
  have c44082 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44083 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44084 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_13
  simp only [← c44082, ← c44083, ← c44084] at e_712_13
  have hr := e_712_13
  linear_combination hr

theorem publicBatchWrapper86_f13897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 59) = a (.wire 70 75) * a (.virt 14028) := by
  have c44085 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44086 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44087 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_14
  simp only [← c44085, ← c44086, ← c44087] at e_712_14
  have hr := e_712_14
  linear_combination hr

theorem publicBatchWrapper86_f13898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 63) = a (.wire 70 75) * a (.virt 14029) := by
  have c44088 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44089 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44090 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_15
  simp only [← c44088, ← c44089, ← c44090] at e_712_15
  have hr := e_712_15
  linear_combination hr

theorem publicBatchWrapper86_f13899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 67) = a (.wire 70 75) * a (.virt 14030) := by
  have c44091 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44092 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44093 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_16
  simp only [← c44091, ← c44092, ← c44093] at e_712_16
  have hr := e_712_16
  linear_combination hr

theorem publicBatchWrapper86_f13900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 71) = a (.wire 70 75) * a (.virt 14031) := by
  have c44094 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44095 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44096 := (publicBatchWrapper86_copies1378 a h).1
  have e_712_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_17
  simp only [← c44094, ← c44095, ← c44096] at e_712_17
  have hr := e_712_17
  linear_combination hr

theorem publicBatchWrapper86_f13901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 75) = a (.wire 70 75) * a (.virt 14032) := by
  have c44097 := (publicBatchWrapper86_copies1378 a h).2.1
  have c44098 := (publicBatchWrapper86_copies1378 a h).2.2.1
  have c44099 := (publicBatchWrapper86_copies1378 a h).2.2.2.1
  have e_712_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_18
  simp only [← c44097, ← c44098, ← c44099] at e_712_18
  have hr := e_712_18
  linear_combination hr

theorem publicBatchWrapper86_f13902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 79) = a (.wire 70 75) * a (.virt 14033) := by
  have c44100 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.1
  have c44101 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.1
  have c44102 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.1
  have e_712_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_19
  simp only [← c44100, ← c44101, ← c44102] at e_712_19
  have hr := e_712_19
  linear_combination hr

theorem publicBatchWrapper86_f13903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 3) = a (.wire 70 75) * a (.virt 14034) := by
  have c44103 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.1
  have c44104 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.1
  have c44105 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.1
  have e_713_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_0
  simp only [← c44103, ← c44104, ← c44105] at e_713_0
  have hr := e_713_0
  linear_combination hr

theorem publicBatchWrapper86_f13904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 7) = a (.wire 70 75) * a (.virt 14035) := by
  have c44106 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44107 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44108 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_1
  simp only [← c44106, ← c44107, ← c44108] at e_713_1
  have hr := e_713_1
  linear_combination hr

theorem publicBatchWrapper86_f13905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 11) = a (.wire 70 75) * a (.virt 14036) := by
  have c44109 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44110 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44111 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_2
  simp only [← c44109, ← c44110, ← c44111] at e_713_2
  have hr := e_713_2
  linear_combination hr

theorem publicBatchWrapper86_f13906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 15) = a (.wire 70 75) * a (.virt 14037) := by
  have c44112 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44113 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44114 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_3
  simp only [← c44112, ← c44113, ← c44114] at e_713_3
  have hr := e_713_3
  linear_combination hr

theorem publicBatchWrapper86_f13907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 19) = a (.wire 70 75) * a (.virt 14038) := by
  have c44115 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44116 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44117 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_4
  simp only [← c44115, ← c44116, ← c44117] at e_713_4
  have hr := e_713_4
  linear_combination hr

theorem publicBatchWrapper86_f13908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 23) = a (.wire 70 75) * a (.virt 14039) := by
  have c44118 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44119 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44120 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_5
  simp only [← c44118, ← c44119, ← c44120] at e_713_5
  have hr := e_713_5
  linear_combination hr

theorem publicBatchWrapper86_f13909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 27) = a (.wire 70 75) * a (.virt 14040) := by
  have c44121 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44122 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44123 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_6
  simp only [← c44121, ← c44122, ← c44123] at e_713_6
  have hr := e_713_6
  linear_combination hr

theorem publicBatchWrapper86_f13910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 31) = a (.wire 70 75) * a (.virt 14041) := by
  have c44124 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44125 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44126 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_7
  simp only [← c44124, ← c44125, ← c44126] at e_713_7
  have hr := e_713_7
  linear_combination hr

theorem publicBatchWrapper86_f13911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 35) = a (.wire 70 75) * a (.virt 14042) := by
  have c44127 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44128 := (publicBatchWrapper86_copies1379 a h).1
  have c44129 := (publicBatchWrapper86_copies1379 a h).2.1
  have e_713_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_8
  simp only [← c44127, ← c44128, ← c44129] at e_713_8
  have hr := e_713_8
  linear_combination hr

theorem publicBatchWrapper86_f13912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 39) = a (.wire 70 75) * a (.virt 14043) := by
  have c44130 := (publicBatchWrapper86_copies1379 a h).2.2.1
  have c44131 := (publicBatchWrapper86_copies1379 a h).2.2.2.1
  have c44132 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.1
  have e_713_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_9
  simp only [← c44130, ← c44131, ← c44132] at e_713_9
  have hr := e_713_9
  linear_combination hr

theorem publicBatchWrapper86_f13913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 43) = a (.wire 70 75) * a (.virt 14044) := by
  have c44133 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.1
  have c44134 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.1
  have c44135 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.1
  have e_713_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_10
  simp only [← c44133, ← c44134, ← c44135] at e_713_10
  have hr := e_713_10
  linear_combination hr

theorem publicBatchWrapper86_f13914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 47) = a (.wire 70 75) * a (.virt 14045) := by
  have c44136 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.1
  have c44137 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.1
  have c44138 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_713_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_11
  simp only [← c44136, ← c44137, ← c44138] at e_713_11
  have hr := e_713_11
  linear_combination hr

theorem publicBatchWrapper86_f13915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 51) = a (.wire 70 75) * a (.virt 14046) := by
  have c44139 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44140 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44141 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_12
  simp only [← c44139, ← c44140, ← c44141] at e_713_12
  have hr := e_713_12
  linear_combination hr

theorem publicBatchWrapper86_f13916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 55) = a (.wire 70 75) * a (.virt 14047) := by
  have c44142 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44143 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44144 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_13
  simp only [← c44142, ← c44143, ← c44144] at e_713_13
  have hr := e_713_13
  linear_combination hr

theorem publicBatchWrapper86_f13917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 59) = a (.wire 70 75) * a (.virt 14048) := by
  have c44145 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44146 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44147 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_14
  simp only [← c44145, ← c44146, ← c44147] at e_713_14
  have hr := e_713_14
  linear_combination hr

theorem publicBatchWrapper86_f13918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 63) = a (.wire 70 75) * a (.virt 14049) := by
  have c44148 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44149 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44150 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_15
  simp only [← c44148, ← c44149, ← c44150] at e_713_15
  have hr := e_713_15
  linear_combination hr

theorem publicBatchWrapper86_f13919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 67) = a (.wire 70 75) * a (.virt 14050) := by
  have c44151 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44152 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44153 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_16
  simp only [← c44151, ← c44152, ← c44153] at e_713_16
  have hr := e_713_16
  linear_combination hr

theorem publicBatchWrapper86_f13920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 71) = a (.wire 70 75) * a (.virt 14051) := by
  have c44154 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44155 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44156 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_17
  simp only [← c44154, ← c44155, ← c44156] at e_713_17
  have hr := e_713_17
  linear_combination hr

theorem publicBatchWrapper86_f13921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 75) = a (.wire 70 75) * a (.virt 14052) := by
  have c44157 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44158 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44159 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_713_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_18
  simp only [← c44157, ← c44158, ← c44159] at e_713_18
  have hr := e_713_18
  linear_combination hr

theorem publicBatchWrapper86_f13922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 79) = a (.wire 70 75) * a (.virt 14053) := by
  have c44160 := (publicBatchWrapper86_copies1380 a h).1
  have c44161 := (publicBatchWrapper86_copies1380 a h).2.1
  have c44162 := (publicBatchWrapper86_copies1380 a h).2.2.1
  have e_713_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_19
  simp only [← c44160, ← c44161, ← c44162] at e_713_19
  have hr := e_713_19
  linear_combination hr

theorem publicBatchWrapper86_f13923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 3) = a (.wire 70 75) * a (.virt 14054) := by
  have c44163 := (publicBatchWrapper86_copies1380 a h).2.2.2.1
  have c44164 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.1
  have c44165 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.1
  have e_714_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_0
  simp only [← c44163, ← c44164, ← c44165] at e_714_0
  have hr := e_714_0
  linear_combination hr

theorem publicBatchWrapper86_f13924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 7) = a (.wire 70 75) * a (.virt 14055) := by
  have c44166 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.1
  have c44167 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.1
  have c44168 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.1
  have e_714_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_1
  simp only [← c44166, ← c44167, ← c44168] at e_714_1
  have hr := e_714_1
  linear_combination hr

theorem publicBatchWrapper86_f13925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 11) = a (.wire 70 75) * a (.virt 14056) := by
  have c44169 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.1
  have c44170 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44171 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_2
  simp only [← c44169, ← c44170, ← c44171] at e_714_2
  have hr := e_714_2
  linear_combination hr

theorem publicBatchWrapper86_f13926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 15) = a (.wire 70 75) * a (.virt 14057) := by
  have c44172 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44173 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44174 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_3
  simp only [← c44172, ← c44173, ← c44174] at e_714_3
  have hr := e_714_3
  linear_combination hr

theorem publicBatchWrapper86_f13927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 19) = a (.wire 70 75) * a (.virt 14058) := by
  have c44175 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44176 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44177 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_4
  simp only [← c44175, ← c44176, ← c44177] at e_714_4
  have hr := e_714_4
  linear_combination hr

theorem publicBatchWrapper86_f13928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 23) = a (.wire 70 75) * a (.virt 14059) := by
  have c44178 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44179 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44180 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_5
  simp only [← c44178, ← c44179, ← c44180] at e_714_5
  have hr := e_714_5
  linear_combination hr

theorem publicBatchWrapper86_f13929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 27) = a (.wire 70 75) * a (.virt 14060) := by
  have c44181 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44182 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44183 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_6
  simp only [← c44181, ← c44182, ← c44183] at e_714_6
  have hr := e_714_6
  linear_combination hr

theorem publicBatchWrapper86_f13930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 31) = a (.wire 70 75) * a (.virt 14061) := by
  have c44184 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44185 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44186 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_7
  simp only [← c44184, ← c44185, ← c44186] at e_714_7
  have hr := e_714_7
  linear_combination hr

theorem publicBatchWrapper86_f13931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 35) = a (.wire 70 75) * a (.virt 14062) := by
  have c44187 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44188 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44189 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_8
  simp only [← c44187, ← c44188, ← c44189] at e_714_8
  have hr := e_714_8
  linear_combination hr

theorem publicBatchWrapper86_f13932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 39) = a (.wire 70 75) * a (.virt 14063) := by
  have c44190 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44191 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44192 := (publicBatchWrapper86_copies1381 a h).1
  have e_714_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_9
  simp only [← c44190, ← c44191, ← c44192] at e_714_9
  have hr := e_714_9
  linear_combination hr

theorem publicBatchWrapper86_f13933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 43) = a (.wire 70 75) * a (.virt 14064) := by
  have c44193 := (publicBatchWrapper86_copies1381 a h).2.1
  have c44194 := (publicBatchWrapper86_copies1381 a h).2.2.1
  have c44195 := (publicBatchWrapper86_copies1381 a h).2.2.2.1
  have e_714_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_10
  simp only [← c44193, ← c44194, ← c44195] at e_714_10
  have hr := e_714_10
  linear_combination hr

theorem publicBatchWrapper86_f13934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 47) = a (.wire 70 75) * a (.virt 14065) := by
  have c44196 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.1
  have c44197 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.1
  have c44198 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.1
  have e_714_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_11
  simp only [← c44196, ← c44197, ← c44198] at e_714_11
  have hr := e_714_11
  linear_combination hr

theorem publicBatchWrapper86_f13935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 51) = a (.wire 70 75) * a (.virt 14066) := by
  have c44199 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.1
  have c44200 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.1
  have c44201 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.1
  have e_714_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_12
  simp only [← c44199, ← c44200, ← c44201] at e_714_12
  have hr := e_714_12
  linear_combination hr

theorem publicBatchWrapper86_f13936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 55) = a (.wire 70 75) * a (.virt 14067) := by
  have c44202 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44203 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44204 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_13
  simp only [← c44202, ← c44203, ← c44204] at e_714_13
  have hr := e_714_13
  linear_combination hr

theorem publicBatchWrapper86_f13937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 59) = a (.wire 70 75) * a (.virt 14068) := by
  have c44205 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44206 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44207 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_14
  simp only [← c44205, ← c44206, ← c44207] at e_714_14
  have hr := e_714_14
  linear_combination hr

theorem publicBatchWrapper86_f13938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 63) = a (.wire 70 75) * a (.virt 14069) := by
  have c44208 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44209 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44210 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_15
  simp only [← c44208, ← c44209, ← c44210] at e_714_15
  have hr := e_714_15
  linear_combination hr

theorem publicBatchWrapper86_f13939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 67) = a (.wire 70 75) * a (.virt 14070) := by
  have c44211 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44212 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44213 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_16
  simp only [← c44211, ← c44212, ← c44213] at e_714_16
  have hr := e_714_16
  linear_combination hr

theorem publicBatchWrapper86_f13940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 71) = a (.wire 70 75) * a (.virt 14071) := by
  have c44214 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44215 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44216 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_17
  simp only [← c44214, ← c44215, ← c44216] at e_714_17
  have hr := e_714_17
  linear_combination hr

theorem publicBatchWrapper86_f13941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 75) = a (.wire 70 75) * a (.virt 14072) := by
  have c44217 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44218 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44219 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_18
  simp only [← c44217, ← c44218, ← c44219] at e_714_18
  have hr := e_714_18
  linear_combination hr

theorem publicBatchWrapper86_f13942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 79) = a (.wire 70 75) * a (.virt 14073) := by
  have c44220 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44221 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44222 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_19
  simp only [← c44220, ← c44221, ← c44222] at e_714_19
  have hr := e_714_19
  linear_combination hr

theorem publicBatchWrapper86_f13943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 3) = a (.wire 70 75) * a (.virt 14074) := by
  have c44223 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44224 := (publicBatchWrapper86_copies1382 a h).1
  have c44225 := (publicBatchWrapper86_copies1382 a h).2.1
  have e_715_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_0
  simp only [← c44223, ← c44224, ← c44225] at e_715_0
  have hr := e_715_0
  linear_combination hr

theorem publicBatchWrapper86_f13944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 7) = a (.wire 70 75) * a (.virt 14075) := by
  have c44226 := (publicBatchWrapper86_copies1382 a h).2.2.1
  have c44227 := (publicBatchWrapper86_copies1382 a h).2.2.2.1
  have c44228 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.1
  have e_715_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_1
  simp only [← c44226, ← c44227, ← c44228] at e_715_1
  have hr := e_715_1
  linear_combination hr

theorem publicBatchWrapper86_f13945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 11) = a (.wire 70 75) * a (.virt 14076) := by
  have c44229 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.1
  have c44230 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.1
  have c44231 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.1
  have e_715_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_2
  simp only [← c44229, ← c44230, ← c44231] at e_715_2
  have hr := e_715_2
  linear_combination hr

theorem publicBatchWrapper86_f13946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 15) = a (.wire 70 75) * a (.virt 14077) := by
  have c44232 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.1
  have c44233 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.1
  have c44234 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_715_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_3
  simp only [← c44232, ← c44233, ← c44234] at e_715_3
  have hr := e_715_3
  linear_combination hr

theorem publicBatchWrapper86_f13947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 19) = a (.wire 70 75) * a (.virt 14078) := by
  have c44235 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44236 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44237 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_4
  simp only [← c44235, ← c44236, ← c44237] at e_715_4
  have hr := e_715_4
  linear_combination hr

theorem publicBatchWrapper86_f13948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 23) = a (.wire 70 75) * a (.virt 14079) := by
  have c44238 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44239 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44240 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_5
  simp only [← c44238, ← c44239, ← c44240] at e_715_5
  have hr := e_715_5
  linear_combination hr

theorem publicBatchWrapper86_f13949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 27) = a (.wire 70 75) * a (.virt 14080) := by
  have c44241 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44242 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44243 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_6
  simp only [← c44241, ← c44242, ← c44243] at e_715_6
  have hr := e_715_6
  linear_combination hr

theorem publicBatchWrapper86_f13950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 31) = a (.wire 70 75) * a (.virt 14081) := by
  have c44244 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44245 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44246 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_7
  simp only [← c44244, ← c44245, ← c44246] at e_715_7
  have hr := e_715_7
  linear_combination hr

theorem publicBatchWrapper86_f13951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 35) = a (.wire 70 75) * a (.virt 14082) := by
  have c44247 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44248 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44249 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_8
  simp only [← c44247, ← c44248, ← c44249] at e_715_8
  have hr := e_715_8
  linear_combination hr

theorem publicBatchWrapper86_f13952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 39) = a (.wire 70 75) * a (.virt 14083) := by
  have c44250 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44251 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44252 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_9
  simp only [← c44250, ← c44251, ← c44252] at e_715_9
  have hr := e_715_9
  linear_combination hr

theorem publicBatchWrapper86_f13953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 43) = a (.wire 70 75) * a (.virt 14084) := by
  have c44253 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44254 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44255 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_715_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_10
  simp only [← c44253, ← c44254, ← c44255] at e_715_10
  have hr := e_715_10
  linear_combination hr

theorem publicBatchWrapper86_f13954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 47) = a (.wire 70 75) * a (.virt 14085) := by
  have c44256 := (publicBatchWrapper86_copies1383 a h).1
  have c44257 := (publicBatchWrapper86_copies1383 a h).2.1
  have c44258 := (publicBatchWrapper86_copies1383 a h).2.2.1
  have e_715_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_11
  simp only [← c44256, ← c44257, ← c44258] at e_715_11
  have hr := e_715_11
  linear_combination hr

theorem publicBatchWrapper86_f13955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 51) = a (.wire 70 75) * a (.virt 14086) := by
  have c44259 := (publicBatchWrapper86_copies1383 a h).2.2.2.1
  have c44260 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.1
  have c44261 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.1
  have e_715_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_12
  simp only [← c44259, ← c44260, ← c44261] at e_715_12
  have hr := e_715_12
  linear_combination hr

theorem publicBatchWrapper86_f13956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 55) = a (.wire 70 75) * a (.virt 14087) := by
  have c44262 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.1
  have c44263 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.1
  have c44264 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.1
  have e_715_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_13
  simp only [← c44262, ← c44263, ← c44264] at e_715_13
  have hr := e_715_13
  linear_combination hr

theorem publicBatchWrapper86_f13957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 59) = a (.wire 70 75) * a (.virt 14088) := by
  have c44265 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.1
  have c44266 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44267 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_14
  simp only [← c44265, ← c44266, ← c44267] at e_715_14
  have hr := e_715_14
  linear_combination hr

theorem publicBatchWrapper86_f13958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 63) = a (.wire 70 75) * a (.virt 14089) := by
  have c44268 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44269 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44270 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_15
  simp only [← c44268, ← c44269, ← c44270] at e_715_15
  have hr := e_715_15
  linear_combination hr

theorem publicBatchWrapper86_f13959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 67) = a (.wire 70 75) * a (.virt 14090) := by
  have c44271 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44272 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44273 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_16
  simp only [← c44271, ← c44272, ← c44273] at e_715_16
  have hr := e_715_16
  linear_combination hr

theorem publicBatchWrapper86_f13960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 71) = a (.wire 70 75) * a (.virt 14091) := by
  have c44274 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44275 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44276 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_17
  simp only [← c44274, ← c44275, ← c44276] at e_715_17
  have hr := e_715_17
  linear_combination hr

theorem publicBatchWrapper86_f13961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 75) = a (.wire 70 75) * a (.virt 14092) := by
  have c44277 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44278 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44279 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_18
  simp only [← c44277, ← c44278, ← c44279] at e_715_18
  have hr := e_715_18
  linear_combination hr

theorem publicBatchWrapper86_f13962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 79) = a (.wire 70 75) * a (.virt 14093) := by
  have c44280 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44281 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44282 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_19
  simp only [← c44280, ← c44281, ← c44282] at e_715_19
  have hr := e_715_19
  linear_combination hr

theorem publicBatchWrapper86_f13963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 3) = a (.wire 70 75) * a (.virt 14094) := by
  have c44283 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44284 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44285 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_0
  simp only [← c44283, ← c44284, ← c44285] at e_716_0
  have hr := e_716_0
  linear_combination hr

theorem publicBatchWrapper86_f13964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 7) = a (.wire 70 75) * a (.virt 14095) := by
  have c44286 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44287 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44288 := (publicBatchWrapper86_copies1384 a h).1
  have e_716_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_1
  simp only [← c44286, ← c44287, ← c44288] at e_716_1
  have hr := e_716_1
  linear_combination hr

theorem publicBatchWrapper86_f13965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 11) = a (.wire 70 75) * a (.virt 14096) := by
  have c44289 := (publicBatchWrapper86_copies1384 a h).2.1
  have c44290 := (publicBatchWrapper86_copies1384 a h).2.2.1
  have c44291 := (publicBatchWrapper86_copies1384 a h).2.2.2.1
  have e_716_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_2
  simp only [← c44289, ← c44290, ← c44291] at e_716_2
  have hr := e_716_2
  linear_combination hr

theorem publicBatchWrapper86_f13966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 15) = a (.wire 70 75) * a (.virt 14097) := by
  have c44292 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.1
  have c44293 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.1
  have c44294 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.1
  have e_716_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_3
  simp only [← c44292, ← c44293, ← c44294] at e_716_3
  have hr := e_716_3
  linear_combination hr

theorem publicBatchWrapper86_f13967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 19) = a (.wire 70 75) * a (.virt 14098) := by
  have c44295 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.1
  have c44296 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.1
  have c44297 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.1
  have e_716_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_4
  simp only [← c44295, ← c44296, ← c44297] at e_716_4
  have hr := e_716_4
  linear_combination hr

theorem publicBatchWrapper86_f13968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 23) = a (.wire 70 75) * a (.virt 14099) := by
  have c44298 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44299 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44300 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_5
  simp only [← c44298, ← c44299, ← c44300] at e_716_5
  have hr := e_716_5
  linear_combination hr

theorem publicBatchWrapper86_f13969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 27) = a (.wire 70 75) * a (.virt 14100) := by
  have c44301 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44302 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44303 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_6
  simp only [← c44301, ← c44302, ← c44303] at e_716_6
  have hr := e_716_6
  linear_combination hr

theorem publicBatchWrapper86_f13970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 31) = a (.wire 70 75) * a (.virt 14101) := by
  have c44304 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44305 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44306 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_7
  simp only [← c44304, ← c44305, ← c44306] at e_716_7
  have hr := e_716_7
  linear_combination hr

theorem publicBatchWrapper86_f13971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 35) = a (.wire 70 75) * a (.virt 14102) := by
  have c44307 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44308 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44309 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_8
  simp only [← c44307, ← c44308, ← c44309] at e_716_8
  have hr := e_716_8
  linear_combination hr

theorem publicBatchWrapper86_f13972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 39) = a (.wire 70 75) * a (.virt 14103) := by
  have c44310 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44311 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44312 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_9
  simp only [← c44310, ← c44311, ← c44312] at e_716_9
  have hr := e_716_9
  linear_combination hr

theorem publicBatchWrapper86_f13973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 43) = a (.wire 70 75) * a (.virt 14104) := by
  have c44313 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44314 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44315 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_10
  simp only [← c44313, ← c44314, ← c44315] at e_716_10
  have hr := e_716_10
  linear_combination hr

theorem publicBatchWrapper86_f13974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 47) = a (.wire 70 75) * a (.virt 14105) := by
  have c44316 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44317 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44318 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_11
  simp only [← c44316, ← c44317, ← c44318] at e_716_11
  have hr := e_716_11
  linear_combination hr

theorem publicBatchWrapper86_f13975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 51) = a (.wire 70 75) * a (.virt 14106) := by
  have c44319 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44320 := (publicBatchWrapper86_copies1385 a h).1
  have c44321 := (publicBatchWrapper86_copies1385 a h).2.1
  have e_716_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_12
  simp only [← c44319, ← c44320, ← c44321] at e_716_12
  have hr := e_716_12
  linear_combination hr

theorem publicBatchWrapper86_f13976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 55) = a (.wire 70 75) * a (.virt 14107) := by
  have c44322 := (publicBatchWrapper86_copies1385 a h).2.2.1
  have c44323 := (publicBatchWrapper86_copies1385 a h).2.2.2.1
  have c44324 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.1
  have e_716_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_13
  simp only [← c44322, ← c44323, ← c44324] at e_716_13
  have hr := e_716_13
  linear_combination hr

theorem publicBatchWrapper86_f13977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 59) = a (.wire 70 75) * a (.virt 14108) := by
  have c44325 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.1
  have c44326 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.1
  have c44327 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.1
  have e_716_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_14
  simp only [← c44325, ← c44326, ← c44327] at e_716_14
  have hr := e_716_14
  linear_combination hr

theorem publicBatchWrapper86_f13978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 63) = a (.wire 70 75) * a (.virt 14109) := by
  have c44328 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.1
  have c44329 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.1
  have c44330 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_716_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_15
  simp only [← c44328, ← c44329, ← c44330] at e_716_15
  have hr := e_716_15
  linear_combination hr

theorem publicBatchWrapper86_f13979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 67) = a (.wire 70 75) * a (.virt 14110) := by
  have c44331 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44332 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44333 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_16
  simp only [← c44331, ← c44332, ← c44333] at e_716_16
  have hr := e_716_16
  linear_combination hr

theorem publicBatchWrapper86_f13980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 71) = a (.wire 70 75) * a (.virt 14111) := by
  have c44334 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44335 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44336 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_17
  simp only [← c44334, ← c44335, ← c44336] at e_716_17
  have hr := e_716_17
  linear_combination hr

theorem publicBatchWrapper86_f13981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 75) = a (.wire 70 75) * a (.virt 14112) := by
  have c44337 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44338 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44339 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_18
  simp only [← c44337, ← c44338, ← c44339] at e_716_18
  have hr := e_716_18
  linear_combination hr

theorem publicBatchWrapper86_f13982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 79) = a (.wire 70 75) * a (.virt 14113) := by
  have c44340 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44341 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44342 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_19
  simp only [← c44340, ← c44341, ← c44342] at e_716_19
  have hr := e_716_19
  linear_combination hr

theorem publicBatchWrapper86_f13983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 3) = a (.wire 70 75) * a (.virt 14114) := by
  have c44343 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44344 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44345 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_0
  simp only [← c44343, ← c44344, ← c44345] at e_717_0
  have hr := e_717_0
  linear_combination hr

theorem publicBatchWrapper86_f13984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 7) = a (.wire 70 75) * a (.virt 14115) := by
  have c44346 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44347 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44348 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_1
  simp only [← c44346, ← c44347, ← c44348] at e_717_1
  have hr := e_717_1
  linear_combination hr

theorem publicBatchWrapper86_f13985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 11) = a (.wire 70 75) * a (.virt 14116) := by
  have c44349 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44350 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44351 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_717_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_2
  simp only [← c44349, ← c44350, ← c44351] at e_717_2
  have hr := e_717_2
  linear_combination hr

theorem publicBatchWrapper86_f13986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 15) = a (.wire 70 75) * a (.virt 14117) := by
  have c44352 := (publicBatchWrapper86_copies1386 a h).1
  have c44353 := (publicBatchWrapper86_copies1386 a h).2.1
  have c44354 := (publicBatchWrapper86_copies1386 a h).2.2.1
  have e_717_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_3
  simp only [← c44352, ← c44353, ← c44354] at e_717_3
  have hr := e_717_3
  linear_combination hr

theorem publicBatchWrapper86_f13987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 19) = a (.wire 70 75) * a (.virt 14118) := by
  have c44355 := (publicBatchWrapper86_copies1386 a h).2.2.2.1
  have c44356 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.1
  have c44357 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.1
  have e_717_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_4
  simp only [← c44355, ← c44356, ← c44357] at e_717_4
  have hr := e_717_4
  linear_combination hr

theorem publicBatchWrapper86_f13988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 23) = a (.wire 70 75) * a (.virt 14119) := by
  have c44358 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.1
  have c44359 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.1
  have c44360 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.1
  have e_717_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_5
  simp only [← c44358, ← c44359, ← c44360] at e_717_5
  have hr := e_717_5
  linear_combination hr

theorem publicBatchWrapper86_f13989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 27) = a (.wire 70 75) * a (.virt 14120) := by
  have c44361 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.1
  have c44362 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44363 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_6
  simp only [← c44361, ← c44362, ← c44363] at e_717_6
  have hr := e_717_6
  linear_combination hr

theorem publicBatchWrapper86_f13990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 31) = a (.wire 70 75) * a (.virt 14121) := by
  have c44364 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44365 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44366 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_7
  simp only [← c44364, ← c44365, ← c44366] at e_717_7
  have hr := e_717_7
  linear_combination hr

theorem publicBatchWrapper86_f13991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 35) = a (.wire 70 75) * a (.virt 14122) := by
  have c44367 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44368 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44369 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_8
  simp only [← c44367, ← c44368, ← c44369] at e_717_8
  have hr := e_717_8
  linear_combination hr

theorem publicBatchWrapper86_f13992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 39) = a (.wire 70 75) * a (.virt 14123) := by
  have c44370 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44371 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44372 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_9
  simp only [← c44370, ← c44371, ← c44372] at e_717_9
  have hr := e_717_9
  linear_combination hr

theorem publicBatchWrapper86_f13993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 43) = a (.wire 70 75) * a (.virt 14124) := by
  have c44373 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44374 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44375 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_10
  simp only [← c44373, ← c44374, ← c44375] at e_717_10
  have hr := e_717_10
  linear_combination hr

theorem publicBatchWrapper86_f13994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 47) = a (.wire 70 75) * a (.virt 14125) := by
  have c44376 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44377 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44378 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_11
  simp only [← c44376, ← c44377, ← c44378] at e_717_11
  have hr := e_717_11
  linear_combination hr

theorem publicBatchWrapper86_f13995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 51) = a (.wire 70 75) * a (.virt 14126) := by
  have c44379 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44380 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44381 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_12
  simp only [← c44379, ← c44380, ← c44381] at e_717_12
  have hr := e_717_12
  linear_combination hr

theorem publicBatchWrapper86_f13996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 55) = a (.wire 70 75) * a (.virt 14127) := by
  have c44382 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44383 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44384 := (publicBatchWrapper86_copies1387 a h).1
  have e_717_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_13
  simp only [← c44382, ← c44383, ← c44384] at e_717_13
  have hr := e_717_13
  linear_combination hr

theorem publicBatchWrapper86_f13997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 59) = a (.wire 70 75) * a (.virt 14128) := by
  have c44385 := (publicBatchWrapper86_copies1387 a h).2.1
  have c44386 := (publicBatchWrapper86_copies1387 a h).2.2.1
  have c44387 := (publicBatchWrapper86_copies1387 a h).2.2.2.1
  have e_717_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_14
  simp only [← c44385, ← c44386, ← c44387] at e_717_14
  have hr := e_717_14
  linear_combination hr

theorem publicBatchWrapper86_f13998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 63) = a (.wire 70 75) * a (.virt 14129) := by
  have c44388 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.1
  have c44389 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.1
  have c44390 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.1
  have e_717_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_15
  simp only [← c44388, ← c44389, ← c44390] at e_717_15
  have hr := e_717_15
  linear_combination hr

theorem publicBatchWrapper86_f13999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 67) = a (.wire 70 75) * a (.virt 14130) := by
  have c44391 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.1
  have c44392 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.1
  have c44393 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.1
  have e_717_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_16
  simp only [← c44391, ← c44392, ← c44393] at e_717_16
  have hr := e_717_16
  linear_combination hr

theorem publicBatchWrapper86_f14000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 71) = a (.wire 70 75) * a (.virt 14131) := by
  have c44394 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44395 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44396 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_17
  simp only [← c44394, ← c44395, ← c44396] at e_717_17
  have hr := e_717_17
  linear_combination hr

theorem publicBatchWrapper86_f14001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 75) = a (.wire 70 75) * a (.virt 14132) := by
  have c44397 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44398 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44399 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_18
  simp only [← c44397, ← c44398, ← c44399] at e_717_18
  have hr := e_717_18
  linear_combination hr

theorem publicBatchWrapper86_f14002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 79) = a (.wire 70 75) * a (.virt 14133) := by
  have c44400 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44401 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44402 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_19
  simp only [← c44400, ← c44401, ← c44402] at e_717_19
  have hr := e_717_19
  linear_combination hr

theorem publicBatchWrapper86_f14003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 3) = a (.wire 70 75) * a (.virt 14134) := by
  have c44403 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44404 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44405 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_0
  simp only [← c44403, ← c44404, ← c44405] at e_718_0
  have hr := e_718_0
  linear_combination hr

theorem publicBatchWrapper86_f14004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 7) = a (.wire 70 75) * a (.virt 14135) := by
  have c44406 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44407 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44408 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_1
  simp only [← c44406, ← c44407, ← c44408] at e_718_1
  have hr := e_718_1
  linear_combination hr

theorem publicBatchWrapper86_f14005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 11) = a (.wire 70 75) * a (.virt 14136) := by
  have c44409 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44410 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44411 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_2
  simp only [← c44409, ← c44410, ← c44411] at e_718_2
  have hr := e_718_2
  linear_combination hr

theorem publicBatchWrapper86_f14006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 15) = a (.wire 70 75) * a (.virt 14137) := by
  have c44412 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44413 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44414 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_3
  simp only [← c44412, ← c44413, ← c44414] at e_718_3
  have hr := e_718_3
  linear_combination hr

theorem publicBatchWrapper86_f14007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 19) = a (.wire 70 75) * a (.virt 14138) := by
  have c44415 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44416 := (publicBatchWrapper86_copies1388 a h).1
  have c44417 := (publicBatchWrapper86_copies1388 a h).2.1
  have e_718_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_4
  simp only [← c44415, ← c44416, ← c44417] at e_718_4
  have hr := e_718_4
  linear_combination hr

theorem publicBatchWrapper86_f14008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 23) = a (.wire 70 75) * a (.virt 14139) := by
  have c44418 := (publicBatchWrapper86_copies1388 a h).2.2.1
  have c44419 := (publicBatchWrapper86_copies1388 a h).2.2.2.1
  have c44420 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.1
  have e_718_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_5
  simp only [← c44418, ← c44419, ← c44420] at e_718_5
  have hr := e_718_5
  linear_combination hr

theorem publicBatchWrapper86_f14009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 27) = a (.wire 70 75) * a (.virt 14140) := by
  have c44421 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.1
  have c44422 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.1
  have c44423 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.1
  have e_718_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_6
  simp only [← c44421, ← c44422, ← c44423] at e_718_6
  have hr := e_718_6
  linear_combination hr

theorem publicBatchWrapper86_f14010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 31) = a (.wire 70 75) * a (.virt 14141) := by
  have c44424 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.1
  have c44425 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.1
  have c44426 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_718_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_7
  simp only [← c44424, ← c44425, ← c44426] at e_718_7
  have hr := e_718_7
  linear_combination hr

theorem publicBatchWrapper86_f14011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 35) = a (.wire 70 75) * a (.virt 14142) := by
  have c44427 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44428 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44429 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_8
  simp only [← c44427, ← c44428, ← c44429] at e_718_8
  have hr := e_718_8
  linear_combination hr

theorem publicBatchWrapper86_f14012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 39) = a (.wire 70 75) * a (.virt 14143) := by
  have c44430 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44431 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44432 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_9
  simp only [← c44430, ← c44431, ← c44432] at e_718_9
  have hr := e_718_9
  linear_combination hr

theorem publicBatchWrapper86_f14013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 43) = a (.wire 70 75) * a (.virt 14144) := by
  have c44433 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44434 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44435 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_10
  simp only [← c44433, ← c44434, ← c44435] at e_718_10
  have hr := e_718_10
  linear_combination hr

theorem publicBatchWrapper86_f14014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 47) = a (.wire 70 75) * a (.virt 14145) := by
  have c44436 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44437 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44438 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_11
  simp only [← c44436, ← c44437, ← c44438] at e_718_11
  have hr := e_718_11
  linear_combination hr

theorem publicBatchWrapper86_f14015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 51) = a (.wire 70 75) * a (.virt 14146) := by
  have c44439 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44440 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44441 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_12
  simp only [← c44439, ← c44440, ← c44441] at e_718_12
  have hr := e_718_12
  linear_combination hr

theorem publicBatchWrapper86_f14016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 55) = a (.wire 70 75) * a (.virt 14147) := by
  have c44442 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44443 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44444 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_13
  simp only [← c44442, ← c44443, ← c44444] at e_718_13
  have hr := e_718_13
  linear_combination hr

theorem publicBatchWrapper86_f14017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 59) = a (.wire 70 75) * a (.virt 14148) := by
  have c44445 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44446 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44447 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_718_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_14
  simp only [← c44445, ← c44446, ← c44447] at e_718_14
  have hr := e_718_14
  linear_combination hr

theorem publicBatchWrapper86_f14018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 63) = a (.wire 70 75) * a (.virt 14149) := by
  have c44448 := (publicBatchWrapper86_copies1389 a h).1
  have c44449 := (publicBatchWrapper86_copies1389 a h).2.1
  have c44450 := (publicBatchWrapper86_copies1389 a h).2.2.1
  have e_718_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_15
  simp only [← c44448, ← c44449, ← c44450] at e_718_15
  have hr := e_718_15
  linear_combination hr

theorem publicBatchWrapper86_f14019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 67) = a (.wire 70 75) * a (.virt 14150) := by
  have c44451 := (publicBatchWrapper86_copies1389 a h).2.2.2.1
  have c44452 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.1
  have c44453 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.1
  have e_718_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_16
  simp only [← c44451, ← c44452, ← c44453] at e_718_16
  have hr := e_718_16
  linear_combination hr

theorem publicBatchWrapper86_f14020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 71) = a (.wire 70 75) * a (.virt 14151) := by
  have c44454 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.1
  have c44455 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.1
  have c44456 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.1
  have e_718_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_17
  simp only [← c44454, ← c44455, ← c44456] at e_718_17
  have hr := e_718_17
  linear_combination hr

theorem publicBatchWrapper86_f14021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 75) = a (.wire 70 75) * a (.virt 14152) := by
  have c44457 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.1
  have c44458 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44459 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_18
  simp only [← c44457, ← c44458, ← c44459] at e_718_18
  have hr := e_718_18
  linear_combination hr

theorem publicBatchWrapper86_f14022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 79) = a (.wire 70 75) * a (.virt 14153) := by
  have c44460 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44461 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44462 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_19
  simp only [← c44460, ← c44461, ← c44462] at e_718_19
  have hr := e_718_19
  linear_combination hr

theorem publicBatchWrapper86_f14023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 3) = a (.wire 70 75) * a (.virt 14154) := by
  have c44463 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44464 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44465 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_0
  simp only [← c44463, ← c44464, ← c44465] at e_719_0
  have hr := e_719_0
  linear_combination hr

theorem publicBatchWrapper86_f14024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 7) = a (.wire 70 75) * a (.virt 14155) := by
  have c44466 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44467 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44468 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_1
  simp only [← c44466, ← c44467, ← c44468] at e_719_1
  have hr := e_719_1
  linear_combination hr

theorem publicBatchWrapper86_f14025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 11) = a (.wire 70 75) * a (.virt 14156) := by
  have c44469 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44470 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44471 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_2
  simp only [← c44469, ← c44470, ← c44471] at e_719_2
  have hr := e_719_2
  linear_combination hr

theorem publicBatchWrapper86_f14026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 15) = a (.wire 70 75) * a (.virt 14157) := by
  have c44472 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44473 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44474 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_3
  simp only [← c44472, ← c44473, ← c44474] at e_719_3
  have hr := e_719_3
  linear_combination hr

theorem publicBatchWrapper86_f14027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 19) = a (.wire 70 75) * a (.virt 14158) := by
  have c44475 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44476 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44477 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_4
  simp only [← c44475, ← c44476, ← c44477] at e_719_4
  have hr := e_719_4
  linear_combination hr

theorem publicBatchWrapper86_f14028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 23) = a (.wire 70 75) * a (.virt 14159) := by
  have c44478 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44479 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44480 := (publicBatchWrapper86_copies1390 a h).1
  have e_719_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_5
  simp only [← c44478, ← c44479, ← c44480] at e_719_5
  have hr := e_719_5
  linear_combination hr

theorem publicBatchWrapper86_f14029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 27) = a (.wire 70 75) * a (.virt 14160) := by
  have c44481 := (publicBatchWrapper86_copies1390 a h).2.1
  have c44482 := (publicBatchWrapper86_copies1390 a h).2.2.1
  have c44483 := (publicBatchWrapper86_copies1390 a h).2.2.2.1
  have e_719_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_6
  simp only [← c44481, ← c44482, ← c44483] at e_719_6
  have hr := e_719_6
  linear_combination hr

theorem publicBatchWrapper86_f14030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 31) = a (.wire 70 75) * a (.virt 14161) := by
  have c44484 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.1
  have c44485 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.1
  have c44486 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.1
  have e_719_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_7
  simp only [← c44484, ← c44485, ← c44486] at e_719_7
  have hr := e_719_7
  linear_combination hr

theorem publicBatchWrapper86_f14031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 35) = a (.wire 70 75) * a (.virt 14162) := by
  have c44487 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.1
  have c44488 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.1
  have c44489 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.1
  have e_719_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_8
  simp only [← c44487, ← c44488, ← c44489] at e_719_8
  have hr := e_719_8
  linear_combination hr

theorem publicBatchWrapper86_f14032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 39) = a (.wire 70 75) * a (.virt 14163) := by
  have c44490 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44491 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44492 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_9
  simp only [← c44490, ← c44491, ← c44492] at e_719_9
  have hr := e_719_9
  linear_combination hr

theorem publicBatchWrapper86_f14033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 43) = a (.wire 70 75) * a (.virt 14164) := by
  have c44493 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44494 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44495 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_10
  simp only [← c44493, ← c44494, ← c44495] at e_719_10
  have hr := e_719_10
  linear_combination hr

theorem publicBatchWrapper86_f14034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 47) = a (.wire 70 75) * a (.virt 14165) := by
  have c44496 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44497 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44498 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_11
  simp only [← c44496, ← c44497, ← c44498] at e_719_11
  have hr := e_719_11
  linear_combination hr

theorem publicBatchWrapper86_f14035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 51) = a (.wire 70 75) * a (.virt 14166) := by
  have c44499 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44500 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44501 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_12
  simp only [← c44499, ← c44500, ← c44501] at e_719_12
  have hr := e_719_12
  linear_combination hr

theorem publicBatchWrapper86_f14036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 55) = a (.wire 70 75) * a (.virt 14167) := by
  have c44502 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44503 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44504 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_13
  simp only [← c44502, ← c44503, ← c44504] at e_719_13
  have hr := e_719_13
  linear_combination hr

theorem publicBatchWrapper86_f14037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 59) = a (.wire 70 75) * a (.virt 14168) := by
  have c44505 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44506 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44507 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_14
  simp only [← c44505, ← c44506, ← c44507] at e_719_14
  have hr := e_719_14
  linear_combination hr

theorem publicBatchWrapper86_f14038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 63) = a (.wire 70 75) * a (.virt 14169) := by
  have c44508 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44509 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44510 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_15
  simp only [← c44508, ← c44509, ← c44510] at e_719_15
  have hr := e_719_15
  linear_combination hr

theorem publicBatchWrapper86_f14039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 67) = a (.wire 72 31) * a (.virt 14210) := by
  have c44511 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44512 := (publicBatchWrapper86_copies1391 a h).1
  have c44513 := (publicBatchWrapper86_copies1391 a h).2.1
  have e_719_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_16
  simp only [← c44511, ← c44512, ← c44513] at e_719_16
  have hr := e_719_16
  linear_combination hr

theorem publicBatchWrapper86_f14040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 71) = a (.wire 72 31) * a (.virt 14211) := by
  have c44514 := (publicBatchWrapper86_copies1391 a h).2.2.1
  have c44515 := (publicBatchWrapper86_copies1391 a h).2.2.2.1
  have c44516 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.1
  have e_719_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_17
  simp only [← c44514, ← c44515, ← c44516] at e_719_17
  have hr := e_719_17
  linear_combination hr

theorem publicBatchWrapper86_f14041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 75) = a (.wire 72 31) * a (.virt 14212) := by
  have c44517 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.1
  have c44518 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.1
  have c44519 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.1
  have e_719_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_18
  simp only [← c44517, ← c44518, ← c44519] at e_719_18
  have hr := e_719_18
  linear_combination hr

theorem publicBatchWrapper86_f14042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 79) = a (.wire 72 31) * a (.virt 14213) := by
  have c44520 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.1
  have c44521 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.1
  have c44522 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_719_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_19
  simp only [← c44520, ← c44521, ← c44522] at e_719_19
  have hr := e_719_19
  linear_combination hr

theorem publicBatchWrapper86_f14043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 3) = a (.wire 72 31) * a (.virt 14214) := by
  have c44523 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44524 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44525 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_0
  simp only [← c44523, ← c44524, ← c44525] at e_720_0
  have hr := e_720_0
  linear_combination hr

theorem publicBatchWrapper86_f14044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 7) = a (.wire 72 31) * a (.virt 14215) := by
  have c44526 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44527 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44528 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_1
  simp only [← c44526, ← c44527, ← c44528] at e_720_1
  have hr := e_720_1
  linear_combination hr

theorem publicBatchWrapper86_f14045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 11) = a (.wire 72 31) * a (.virt 14216) := by
  have c44529 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44530 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44531 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_2
  simp only [← c44529, ← c44530, ← c44531] at e_720_2
  have hr := e_720_2
  linear_combination hr

theorem publicBatchWrapper86_f14046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 15) = a (.wire 72 31) * a (.virt 14217) := by
  have c44532 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44533 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44534 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_3
  simp only [← c44532, ← c44533, ← c44534] at e_720_3
  have hr := e_720_3
  linear_combination hr

theorem publicBatchWrapper86_f14047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 19) = a (.wire 72 31) * a (.virt 14218) := by
  have c44535 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44536 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44537 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_4
  simp only [← c44535, ← c44536, ← c44537] at e_720_4
  have hr := e_720_4
  linear_combination hr

theorem publicBatchWrapper86_f14048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 23) = a (.wire 72 31) * a (.virt 14219) := by
  have c44538 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44539 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44540 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_5
  simp only [← c44538, ← c44539, ← c44540] at e_720_5
  have hr := e_720_5
  linear_combination hr

theorem publicBatchWrapper86_f14049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 27) = a (.wire 72 31) * a (.virt 14220) := by
  have c44541 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44542 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44543 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_720_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_6
  simp only [← c44541, ← c44542, ← c44543] at e_720_6
  have hr := e_720_6
  linear_combination hr

theorem publicBatchWrapper86_f14050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 31) = a (.wire 72 31) * a (.virt 14221) := by
  have c44544 := (publicBatchWrapper86_copies1392 a h).1
  have c44545 := (publicBatchWrapper86_copies1392 a h).2.1
  have c44546 := (publicBatchWrapper86_copies1392 a h).2.2.1
  have e_720_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_7
  simp only [← c44544, ← c44545, ← c44546] at e_720_7
  have hr := e_720_7
  linear_combination hr

theorem publicBatchWrapper86_f14051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 35) = a (.wire 72 31) * a (.virt 14222) := by
  have c44547 := (publicBatchWrapper86_copies1392 a h).2.2.2.1
  have c44548 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.1
  have c44549 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.1
  have e_720_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_8
  simp only [← c44547, ← c44548, ← c44549] at e_720_8
  have hr := e_720_8
  linear_combination hr

theorem publicBatchWrapper86_f14052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 39) = a (.wire 72 31) * a (.virt 14223) := by
  have c44550 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.1
  have c44551 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.1
  have c44552 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.1
  have e_720_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_9
  simp only [← c44550, ← c44551, ← c44552] at e_720_9
  have hr := e_720_9
  linear_combination hr

theorem publicBatchWrapper86_f14053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 43) = a (.wire 72 31) * a (.virt 14224) := by
  have c44553 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.1
  have c44554 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44555 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_10
  simp only [← c44553, ← c44554, ← c44555] at e_720_10
  have hr := e_720_10
  linear_combination hr

theorem publicBatchWrapper86_f14054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 47) = a (.wire 72 31) * a (.virt 14225) := by
  have c44556 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44557 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44558 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_11
  simp only [← c44556, ← c44557, ← c44558] at e_720_11
  have hr := e_720_11
  linear_combination hr

theorem publicBatchWrapper86_f14055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 51) = a (.wire 72 31) * a (.virt 14226) := by
  have c44559 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44560 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44561 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_12
  simp only [← c44559, ← c44560, ← c44561] at e_720_12
  have hr := e_720_12
  linear_combination hr

theorem publicBatchWrapper86_f14056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 55) = a (.wire 72 31) * a (.virt 14227) := by
  have c44562 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44563 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44564 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_13
  simp only [← c44562, ← c44563, ← c44564] at e_720_13
  have hr := e_720_13
  linear_combination hr

theorem publicBatchWrapper86_f14057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 59) = a (.wire 72 31) * a (.virt 14228) := by
  have c44565 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44566 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44567 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_14
  simp only [← c44565, ← c44566, ← c44567] at e_720_14
  have hr := e_720_14
  linear_combination hr

theorem publicBatchWrapper86_f14058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 63) = a (.wire 72 31) * a (.virt 14229) := by
  have c44568 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44569 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44570 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_15
  simp only [← c44568, ← c44569, ← c44570] at e_720_15
  have hr := e_720_15
  linear_combination hr

theorem publicBatchWrapper86_f14059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 67) = a (.wire 72 31) * a (.virt 14230) := by
  have c44571 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44572 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44573 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_16
  simp only [← c44571, ← c44572, ← c44573] at e_720_16
  have hr := e_720_16
  linear_combination hr

theorem publicBatchWrapper86_f14060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 71) = a (.wire 72 31) * a (.virt 14231) := by
  have c44574 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44575 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44576 := (publicBatchWrapper86_copies1393 a h).1
  have e_720_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_17
  simp only [← c44574, ← c44575, ← c44576] at e_720_17
  have hr := e_720_17
  linear_combination hr

theorem publicBatchWrapper86_f14061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 75) = a (.wire 72 31) * a (.virt 14232) := by
  have c44577 := (publicBatchWrapper86_copies1393 a h).2.1
  have c44578 := (publicBatchWrapper86_copies1393 a h).2.2.1
  have c44579 := (publicBatchWrapper86_copies1393 a h).2.2.2.1
  have e_720_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_18
  simp only [← c44577, ← c44578, ← c44579] at e_720_18
  have hr := e_720_18
  linear_combination hr

theorem publicBatchWrapper86_f14062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 79) = a (.wire 72 31) * a (.virt 14233) := by
  have c44580 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.1
  have c44581 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.1
  have c44582 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.1
  have e_720_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_19
  simp only [← c44580, ← c44581, ← c44582] at e_720_19
  have hr := e_720_19
  linear_combination hr

theorem publicBatchWrapper86_f14063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 3) = a (.wire 72 31) * a (.virt 14234) := by
  have c44583 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.1
  have c44584 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.1
  have c44585 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.1
  have e_721_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_0
  simp only [← c44583, ← c44584, ← c44585] at e_721_0
  have hr := e_721_0
  linear_combination hr

theorem publicBatchWrapper86_f14064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 7) = a (.wire 72 31) * a (.virt 14235) := by
  have c44586 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44587 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44588 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_1
  simp only [← c44586, ← c44587, ← c44588] at e_721_1
  have hr := e_721_1
  linear_combination hr

theorem publicBatchWrapper86_f14065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 11) = a (.wire 72 31) * a (.virt 14236) := by
  have c44589 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44590 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44591 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_2
  simp only [← c44589, ← c44590, ← c44591] at e_721_2
  have hr := e_721_2
  linear_combination hr

theorem publicBatchWrapper86_f14066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 15) = a (.wire 72 31) * a (.virt 14237) := by
  have c44592 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44593 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44594 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_3
  simp only [← c44592, ← c44593, ← c44594] at e_721_3
  have hr := e_721_3
  linear_combination hr

theorem publicBatchWrapper86_f14067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 19) = a (.wire 72 31) * a (.virt 14238) := by
  have c44595 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44596 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44597 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_4
  simp only [← c44595, ← c44596, ← c44597] at e_721_4
  have hr := e_721_4
  linear_combination hr

theorem publicBatchWrapper86_f14068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 23) = a (.wire 72 31) * a (.virt 14239) := by
  have c44598 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44599 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44600 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_5
  simp only [← c44598, ← c44599, ← c44600] at e_721_5
  have hr := e_721_5
  linear_combination hr

theorem publicBatchWrapper86_f14069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 27) = a (.wire 72 31) * a (.virt 14240) := by
  have c44601 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44602 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44603 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_6
  simp only [← c44601, ← c44602, ← c44603] at e_721_6
  have hr := e_721_6
  linear_combination hr

theorem publicBatchWrapper86_f14070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 31) = a (.wire 72 31) * a (.virt 14241) := by
  have c44604 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44605 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44606 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_7
  simp only [← c44604, ← c44605, ← c44606] at e_721_7
  have hr := e_721_7
  linear_combination hr

theorem publicBatchWrapper86_f14071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 35) = a (.wire 72 31) * a (.virt 14242) := by
  have c44607 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44608 := (publicBatchWrapper86_copies1394 a h).1
  have c44609 := (publicBatchWrapper86_copies1394 a h).2.1
  have e_721_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_8
  simp only [← c44607, ← c44608, ← c44609] at e_721_8
  have hr := e_721_8
  linear_combination hr

theorem publicBatchWrapper86_f14072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 39) = a (.wire 72 31) * a (.virt 14243) := by
  have c44610 := (publicBatchWrapper86_copies1394 a h).2.2.1
  have c44611 := (publicBatchWrapper86_copies1394 a h).2.2.2.1
  have c44612 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.1
  have e_721_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_9
  simp only [← c44610, ← c44611, ← c44612] at e_721_9
  have hr := e_721_9
  linear_combination hr

theorem publicBatchWrapper86_f14073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 43) = a (.wire 72 31) * a (.virt 14244) := by
  have c44613 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.1
  have c44614 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.1
  have c44615 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.1
  have e_721_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_10
  simp only [← c44613, ← c44614, ← c44615] at e_721_10
  have hr := e_721_10
  linear_combination hr

theorem publicBatchWrapper86_f14074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 47) = a (.wire 72 31) * a (.virt 14245) := by
  have c44616 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.1
  have c44617 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.1
  have c44618 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_721_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_11
  simp only [← c44616, ← c44617, ← c44618] at e_721_11
  have hr := e_721_11
  linear_combination hr

theorem publicBatchWrapper86_f14075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 51) = a (.wire 72 31) * a (.virt 14246) := by
  have c44619 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44620 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44621 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_12
  simp only [← c44619, ← c44620, ← c44621] at e_721_12
  have hr := e_721_12
  linear_combination hr

theorem publicBatchWrapper86_f14076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 55) = a (.wire 72 31) * a (.virt 14247) := by
  have c44622 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44623 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44624 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_13
  simp only [← c44622, ← c44623, ← c44624] at e_721_13
  have hr := e_721_13
  linear_combination hr

theorem publicBatchWrapper86_f14077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 59) = a (.wire 72 31) * a (.virt 14248) := by
  have c44625 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44626 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44627 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_14
  simp only [← c44625, ← c44626, ← c44627] at e_721_14
  have hr := e_721_14
  linear_combination hr

theorem publicBatchWrapper86_f14078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 63) = a (.wire 72 31) * a (.virt 14249) := by
  have c44628 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44629 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44630 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_15
  simp only [← c44628, ← c44629, ← c44630] at e_721_15
  have hr := e_721_15
  linear_combination hr

theorem publicBatchWrapper86_f14079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 67) = a (.wire 72 31) * a (.virt 14250) := by
  have c44631 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44632 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44633 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_16
  simp only [← c44631, ← c44632, ← c44633] at e_721_16
  have hr := e_721_16
  linear_combination hr

theorem publicBatchWrapper86_f14080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 71) = a (.wire 72 31) * a (.virt 14251) := by
  have c44634 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44635 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44636 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_17
  simp only [← c44634, ← c44635, ← c44636] at e_721_17
  have hr := e_721_17
  linear_combination hr

theorem publicBatchWrapper86_f14081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 75) = a (.wire 72 31) * a (.virt 14252) := by
  have c44637 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44638 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44639 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_721_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_18
  simp only [← c44637, ← c44638, ← c44639] at e_721_18
  have hr := e_721_18
  linear_combination hr

theorem publicBatchWrapper86_f14082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 79) = a (.wire 72 31) * a (.virt 14253) := by
  have c44640 := (publicBatchWrapper86_copies1395 a h).1
  have c44641 := (publicBatchWrapper86_copies1395 a h).2.1
  have c44642 := (publicBatchWrapper86_copies1395 a h).2.2.1
  have e_721_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_19
  simp only [← c44640, ← c44641, ← c44642] at e_721_19
  have hr := e_721_19
  linear_combination hr

theorem publicBatchWrapper86_f14083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 3) = a (.wire 72 31) * a (.virt 14254) := by
  have c44643 := (publicBatchWrapper86_copies1395 a h).2.2.2.1
  have c44644 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.1
  have c44645 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.1
  have e_722_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_0
  simp only [← c44643, ← c44644, ← c44645] at e_722_0
  have hr := e_722_0
  linear_combination hr

theorem publicBatchWrapper86_f14084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 7) = a (.wire 72 31) * a (.virt 14255) := by
  have c44646 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.1
  have c44647 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.1
  have c44648 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.1
  have e_722_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_1
  simp only [← c44646, ← c44647, ← c44648] at e_722_1
  have hr := e_722_1
  linear_combination hr

theorem publicBatchWrapper86_f14085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 11) = a (.wire 72 31) * a (.virt 14256) := by
  have c44649 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.1
  have c44650 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44651 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_2
  simp only [← c44649, ← c44650, ← c44651] at e_722_2
  have hr := e_722_2
  linear_combination hr

theorem publicBatchWrapper86_f14086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 15) = a (.wire 72 31) * a (.virt 14257) := by
  have c44652 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44653 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44654 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_3
  simp only [← c44652, ← c44653, ← c44654] at e_722_3
  have hr := e_722_3
  linear_combination hr

theorem publicBatchWrapper86_f14087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 19) = a (.wire 72 31) * a (.virt 14258) := by
  have c44655 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44656 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44657 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_4
  simp only [← c44655, ← c44656, ← c44657] at e_722_4
  have hr := e_722_4
  linear_combination hr

theorem publicBatchWrapper86_f14088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 23) = a (.wire 72 31) * a (.virt 14259) := by
  have c44658 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44659 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44660 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_5
  simp only [← c44658, ← c44659, ← c44660] at e_722_5
  have hr := e_722_5
  linear_combination hr

theorem publicBatchWrapper86_f14089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 27) = a (.wire 72 31) * a (.virt 14260) := by
  have c44661 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44662 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44663 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_6
  simp only [← c44661, ← c44662, ← c44663] at e_722_6
  have hr := e_722_6
  linear_combination hr

theorem publicBatchWrapper86_f14090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 31) = a (.wire 72 31) * a (.virt 14261) := by
  have c44664 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44665 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44666 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_7
  simp only [← c44664, ← c44665, ← c44666] at e_722_7
  have hr := e_722_7
  linear_combination hr

theorem publicBatchWrapper86_f14091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 35) = a (.wire 72 31) * a (.virt 14262) := by
  have c44667 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44668 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44669 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_8
  simp only [← c44667, ← c44668, ← c44669] at e_722_8
  have hr := e_722_8
  linear_combination hr

theorem publicBatchWrapper86_f14092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 39) = a (.wire 72 31) * a (.virt 14263) := by
  have c44670 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44671 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44672 := (publicBatchWrapper86_copies1396 a h).1
  have e_722_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_9
  simp only [← c44670, ← c44671, ← c44672] at e_722_9
  have hr := e_722_9
  linear_combination hr

theorem publicBatchWrapper86_f14093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 43) = a (.wire 72 31) * a (.virt 14264) := by
  have c44673 := (publicBatchWrapper86_copies1396 a h).2.1
  have c44674 := (publicBatchWrapper86_copies1396 a h).2.2.1
  have c44675 := (publicBatchWrapper86_copies1396 a h).2.2.2.1
  have e_722_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_10
  simp only [← c44673, ← c44674, ← c44675] at e_722_10
  have hr := e_722_10
  linear_combination hr

theorem publicBatchWrapper86_f14094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 47) = a (.wire 72 31) * a (.virt 14265) := by
  have c44676 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.1
  have c44677 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.1
  have c44678 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.1
  have e_722_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_11
  simp only [← c44676, ← c44677, ← c44678] at e_722_11
  have hr := e_722_11
  linear_combination hr

theorem publicBatchWrapper86_f14095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 51) = a (.wire 72 31) * a (.virt 14266) := by
  have c44679 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.1
  have c44680 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.1
  have c44681 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.1
  have e_722_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_12
  simp only [← c44679, ← c44680, ← c44681] at e_722_12
  have hr := e_722_12
  linear_combination hr

theorem publicBatchWrapper86_f14096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 55) = a (.wire 72 31) * a (.virt 14267) := by
  have c44682 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44683 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44684 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_13
  simp only [← c44682, ← c44683, ← c44684] at e_722_13
  have hr := e_722_13
  linear_combination hr

theorem publicBatchWrapper86_f14097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 59) = a (.wire 72 31) * a (.virt 14268) := by
  have c44685 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44686 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44687 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_14
  simp only [← c44685, ← c44686, ← c44687] at e_722_14
  have hr := e_722_14
  linear_combination hr

theorem publicBatchWrapper86_f14098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 63) = a (.wire 72 31) * a (.virt 14269) := by
  have c44688 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44689 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44690 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_15
  simp only [← c44688, ← c44689, ← c44690] at e_722_15
  have hr := e_722_15
  linear_combination hr

theorem publicBatchWrapper86_f14099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 67) = a (.wire 72 31) * a (.virt 14270) := by
  have c44691 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44692 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44693 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_16
  simp only [← c44691, ← c44692, ← c44693] at e_722_16
  have hr := e_722_16
  linear_combination hr

theorem publicBatchWrapper86_f14100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 71) = a (.wire 72 31) * a (.virt 14271) := by
  have c44694 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44695 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44696 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_17
  simp only [← c44694, ← c44695, ← c44696] at e_722_17
  have hr := e_722_17
  linear_combination hr

theorem publicBatchWrapper86_f14101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 75) = a (.wire 72 31) * a (.virt 14272) := by
  have c44697 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44698 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44699 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_18
  simp only [← c44697, ← c44698, ← c44699] at e_722_18
  have hr := e_722_18
  linear_combination hr

theorem publicBatchWrapper86_f14102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 79) = a (.wire 72 31) * a (.virt 14273) := by
  have c44700 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44701 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44702 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_19
  simp only [← c44700, ← c44701, ← c44702] at e_722_19
  have hr := e_722_19
  linear_combination hr

theorem publicBatchWrapper86_f14103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 3) = a (.wire 72 31) * a (.virt 14274) := by
  have c44703 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44704 := (publicBatchWrapper86_copies1397 a h).1
  have c44705 := (publicBatchWrapper86_copies1397 a h).2.1
  have e_723_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_0
  simp only [← c44703, ← c44704, ← c44705] at e_723_0
  have hr := e_723_0
  linear_combination hr

theorem publicBatchWrapper86_f14104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 7) = a (.wire 72 31) * a (.virt 14275) := by
  have c44706 := (publicBatchWrapper86_copies1397 a h).2.2.1
  have c44707 := (publicBatchWrapper86_copies1397 a h).2.2.2.1
  have c44708 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.1
  have e_723_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_1
  simp only [← c44706, ← c44707, ← c44708] at e_723_1
  have hr := e_723_1
  linear_combination hr

theorem publicBatchWrapper86_f14105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 11) = a (.wire 72 31) * a (.virt 14276) := by
  have c44709 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.1
  have c44710 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.1
  have c44711 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.1
  have e_723_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_2
  simp only [← c44709, ← c44710, ← c44711] at e_723_2
  have hr := e_723_2
  linear_combination hr

theorem publicBatchWrapper86_f14106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 15) = a (.wire 72 31) * a (.virt 14277) := by
  have c44712 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.1
  have c44713 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.1
  have c44714 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_723_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_3
  simp only [← c44712, ← c44713, ← c44714] at e_723_3
  have hr := e_723_3
  linear_combination hr

theorem publicBatchWrapper86_f14107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 19) = a (.wire 72 31) * a (.virt 14278) := by
  have c44715 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44716 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44717 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_4
  simp only [← c44715, ← c44716, ← c44717] at e_723_4
  have hr := e_723_4
  linear_combination hr

theorem publicBatchWrapper86_f14108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 23) = a (.wire 72 31) * a (.virt 14279) := by
  have c44718 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44719 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44720 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_5
  simp only [← c44718, ← c44719, ← c44720] at e_723_5
  have hr := e_723_5
  linear_combination hr

theorem publicBatchWrapper86_f14109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 27) = a (.wire 72 31) * a (.virt 14280) := by
  have c44721 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44722 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44723 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_6
  simp only [← c44721, ← c44722, ← c44723] at e_723_6
  have hr := e_723_6
  linear_combination hr

theorem publicBatchWrapper86_f14110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 31) = a (.wire 72 31) * a (.virt 14281) := by
  have c44724 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44725 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44726 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_7
  simp only [← c44724, ← c44725, ← c44726] at e_723_7
  have hr := e_723_7
  linear_combination hr

theorem publicBatchWrapper86_f14111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 35) = a (.wire 72 31) * a (.virt 14282) := by
  have c44727 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44728 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44729 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_8
  simp only [← c44727, ← c44728, ← c44729] at e_723_8
  have hr := e_723_8
  linear_combination hr

theorem publicBatchWrapper86_f14112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 39) = a (.wire 72 31) * a (.virt 14283) := by
  have c44730 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44731 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44732 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_9
  simp only [← c44730, ← c44731, ← c44732] at e_723_9
  have hr := e_723_9
  linear_combination hr

theorem publicBatchWrapper86_f14113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 43) = a (.wire 72 31) * a (.virt 14284) := by
  have c44733 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44734 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44735 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_723_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_10
  simp only [← c44733, ← c44734, ← c44735] at e_723_10
  have hr := e_723_10
  linear_combination hr

theorem publicBatchWrapper86_f14114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 47) = a (.wire 72 31) * a (.virt 14285) := by
  have c44736 := (publicBatchWrapper86_copies1398 a h).1
  have c44737 := (publicBatchWrapper86_copies1398 a h).2.1
  have c44738 := (publicBatchWrapper86_copies1398 a h).2.2.1
  have e_723_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_11
  simp only [← c44736, ← c44737, ← c44738] at e_723_11
  have hr := e_723_11
  linear_combination hr

theorem publicBatchWrapper86_f14115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 51) = a (.wire 72 31) * a (.virt 14286) := by
  have c44739 := (publicBatchWrapper86_copies1398 a h).2.2.2.1
  have c44740 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.1
  have c44741 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.1
  have e_723_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_12
  simp only [← c44739, ← c44740, ← c44741] at e_723_12
  have hr := e_723_12
  linear_combination hr

theorem publicBatchWrapper86_f14116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 55) = a (.wire 72 31) * a (.virt 14287) := by
  have c44742 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.1
  have c44743 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.1
  have c44744 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.1
  have e_723_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_13
  simp only [← c44742, ← c44743, ← c44744] at e_723_13
  have hr := e_723_13
  linear_combination hr

theorem publicBatchWrapper86_f14117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 59) = a (.wire 72 31) * a (.virt 14288) := by
  have c44745 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.1
  have c44746 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44747 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_14
  simp only [← c44745, ← c44746, ← c44747] at e_723_14
  have hr := e_723_14
  linear_combination hr

theorem publicBatchWrapper86_f14118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 63) = a (.wire 72 31) * a (.virt 14289) := by
  have c44748 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44749 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44750 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_15
  simp only [← c44748, ← c44749, ← c44750] at e_723_15
  have hr := e_723_15
  linear_combination hr

theorem publicBatchWrapper86_f14119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 67) = a (.wire 72 31) * a (.virt 14290) := by
  have c44751 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44752 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44753 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_16
  simp only [← c44751, ← c44752, ← c44753] at e_723_16
  have hr := e_723_16
  linear_combination hr

theorem publicBatchWrapper86_f14120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 71) = a (.wire 72 31) * a (.virt 14291) := by
  have c44754 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44755 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44756 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_17
  simp only [← c44754, ← c44755, ← c44756] at e_723_17
  have hr := e_723_17
  linear_combination hr

theorem publicBatchWrapper86_f14121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 75) = a (.wire 72 31) * a (.virt 14292) := by
  have c44757 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44758 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44759 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_18
  simp only [← c44757, ← c44758, ← c44759] at e_723_18
  have hr := e_723_18
  linear_combination hr

theorem publicBatchWrapper86_f14122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 79) = a (.wire 72 31) * a (.virt 14293) := by
  have c44760 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44761 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44762 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_19
  simp only [← c44760, ← c44761, ← c44762] at e_723_19
  have hr := e_723_19
  linear_combination hr

theorem publicBatchWrapper86_f14123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 3) = a (.wire 72 31) * a (.virt 14294) := by
  have c44763 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44764 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44765 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_0
  simp only [← c44763, ← c44764, ← c44765] at e_724_0
  have hr := e_724_0
  linear_combination hr

theorem publicBatchWrapper86_f14124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 7) = a (.wire 72 31) * a (.virt 14295) := by
  have c44766 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44767 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44768 := (publicBatchWrapper86_copies1399 a h).1
  have e_724_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_1
  simp only [← c44766, ← c44767, ← c44768] at e_724_1
  have hr := e_724_1
  linear_combination hr

theorem publicBatchWrapper86_f14125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 11) = a (.wire 72 31) * a (.virt 14296) := by
  have c44769 := (publicBatchWrapper86_copies1399 a h).2.1
  have c44770 := (publicBatchWrapper86_copies1399 a h).2.2.1
  have c44771 := (publicBatchWrapper86_copies1399 a h).2.2.2.1
  have e_724_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_2
  simp only [← c44769, ← c44770, ← c44771] at e_724_2
  have hr := e_724_2
  linear_combination hr

theorem publicBatchWrapper86_f14126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 15) = a (.wire 72 31) * a (.virt 14297) := by
  have c44772 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.1
  have c44773 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.1
  have c44774 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.1
  have e_724_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_3
  simp only [← c44772, ← c44773, ← c44774] at e_724_3
  have hr := e_724_3
  linear_combination hr

theorem publicBatchWrapper86_f14127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 19) = a (.wire 72 31) * a (.virt 14298) := by
  have c44775 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.1
  have c44776 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.1
  have c44777 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.1
  have e_724_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_4
  simp only [← c44775, ← c44776, ← c44777] at e_724_4
  have hr := e_724_4
  linear_combination hr

theorem publicBatchWrapper86_f14128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 23) = a (.wire 72 31) * a (.virt 14299) := by
  have c44778 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44779 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44780 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_5
  simp only [← c44778, ← c44779, ← c44780] at e_724_5
  have hr := e_724_5
  linear_combination hr

theorem publicBatchWrapper86_f14129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 27) = a (.wire 72 31) * a (.virt 14300) := by
  have c44781 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44782 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44783 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_6
  simp only [← c44781, ← c44782, ← c44783] at e_724_6
  have hr := e_724_6
  linear_combination hr

theorem publicBatchWrapper86_f14130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 31) = a (.wire 72 31) * a (.virt 14301) := by
  have c44784 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44785 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44786 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_7
  simp only [← c44784, ← c44785, ← c44786] at e_724_7
  have hr := e_724_7
  linear_combination hr

theorem publicBatchWrapper86_f14131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 35) = a (.wire 72 31) * a (.virt 14302) := by
  have c44787 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44788 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44789 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_8
  simp only [← c44787, ← c44788, ← c44789] at e_724_8
  have hr := e_724_8
  linear_combination hr

theorem publicBatchWrapper86_f14132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 39) = a (.wire 72 31) * a (.virt 14303) := by
  have c44790 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44791 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44792 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_9
  simp only [← c44790, ← c44791, ← c44792] at e_724_9
  have hr := e_724_9
  linear_combination hr

theorem publicBatchWrapper86_f14133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 43) = a (.wire 72 31) * a (.virt 14304) := by
  have c44793 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44794 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44795 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_10
  simp only [← c44793, ← c44794, ← c44795] at e_724_10
  have hr := e_724_10
  linear_combination hr

theorem publicBatchWrapper86_f14134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 47) = a (.wire 72 31) * a (.virt 14305) := by
  have c44796 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44797 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44798 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_11
  simp only [← c44796, ← c44797, ← c44798] at e_724_11
  have hr := e_724_11
  linear_combination hr

theorem publicBatchWrapper86_f14135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 51) = a (.wire 72 31) * a (.virt 14306) := by
  have c44799 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44800 := (publicBatchWrapper86_copies1400 a h).1
  have c44801 := (publicBatchWrapper86_copies1400 a h).2.1
  have e_724_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_12
  simp only [← c44799, ← c44800, ← c44801] at e_724_12
  have hr := e_724_12
  linear_combination hr

theorem publicBatchWrapper86_f14136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 55) = a (.wire 72 31) * a (.virt 14307) := by
  have c44802 := (publicBatchWrapper86_copies1400 a h).2.2.1
  have c44803 := (publicBatchWrapper86_copies1400 a h).2.2.2.1
  have c44804 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.1
  have e_724_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_13
  simp only [← c44802, ← c44803, ← c44804] at e_724_13
  have hr := e_724_13
  linear_combination hr

theorem publicBatchWrapper86_f14137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 59) = a (.wire 72 31) * a (.virt 14308) := by
  have c44805 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.1
  have c44806 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.1
  have c44807 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.1
  have e_724_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_14
  simp only [← c44805, ← c44806, ← c44807] at e_724_14
  have hr := e_724_14
  linear_combination hr

theorem publicBatchWrapper86_f14138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 63) = a (.wire 72 31) * a (.virt 14309) := by
  have c44808 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.1
  have c44809 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.1
  have c44810 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_724_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_15
  simp only [← c44808, ← c44809, ← c44810] at e_724_15
  have hr := e_724_15
  linear_combination hr

theorem publicBatchWrapper86_f14139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 67) = a (.wire 72 31) * a (.virt 14310) := by
  have c44811 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44812 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44813 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_16
  simp only [← c44811, ← c44812, ← c44813] at e_724_16
  have hr := e_724_16
  linear_combination hr

theorem publicBatchWrapper86_f14140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 71) = a (.wire 72 31) * a (.virt 14311) := by
  have c44814 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44815 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44816 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_17
  simp only [← c44814, ← c44815, ← c44816] at e_724_17
  have hr := e_724_17
  linear_combination hr

theorem publicBatchWrapper86_f14141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 75) = a (.wire 72 31) * a (.virt 14312) := by
  have c44817 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44818 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44819 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_18
  simp only [← c44817, ← c44818, ← c44819] at e_724_18
  have hr := e_724_18
  linear_combination hr

theorem publicBatchWrapper86_f14142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 79) = a (.wire 72 31) * a (.virt 14313) := by
  have c44820 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44821 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44822 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_19
  simp only [← c44820, ← c44821, ← c44822] at e_724_19
  have hr := e_724_19
  linear_combination hr

theorem publicBatchWrapper86_f14143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 3) = a (.wire 72 31) * a (.virt 14314) := by
  have c44823 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44824 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44825 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_0
  simp only [← c44823, ← c44824, ← c44825] at e_725_0
  have hr := e_725_0
  linear_combination hr

theorem publicBatchWrapper86_f14144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 7) = a (.wire 72 31) * a (.virt 14315) := by
  have c44826 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44827 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44828 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_1
  simp only [← c44826, ← c44827, ← c44828] at e_725_1
  have hr := e_725_1
  linear_combination hr

theorem publicBatchWrapper86_f14145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 11) = a (.wire 72 31) * a (.virt 14316) := by
  have c44829 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44830 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44831 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_725_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_2
  simp only [← c44829, ← c44830, ← c44831] at e_725_2
  have hr := e_725_2
  linear_combination hr

theorem publicBatchWrapper86_f14146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 15) = a (.wire 72 31) * a (.virt 14317) := by
  have c44832 := (publicBatchWrapper86_copies1401 a h).1
  have c44833 := (publicBatchWrapper86_copies1401 a h).2.1
  have c44834 := (publicBatchWrapper86_copies1401 a h).2.2.1
  have e_725_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_3
  simp only [← c44832, ← c44833, ← c44834] at e_725_3
  have hr := e_725_3
  linear_combination hr

theorem publicBatchWrapper86_f14147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 19) = a (.wire 72 31) * a (.virt 14318) := by
  have c44835 := (publicBatchWrapper86_copies1401 a h).2.2.2.1
  have c44836 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.1
  have c44837 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.1
  have e_725_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_4
  simp only [← c44835, ← c44836, ← c44837] at e_725_4
  have hr := e_725_4
  linear_combination hr

theorem publicBatchWrapper86_f14148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 23) = a (.wire 72 31) * a (.virt 14319) := by
  have c44838 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.1
  have c44839 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.1
  have c44840 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.1
  have e_725_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_5
  simp only [← c44838, ← c44839, ← c44840] at e_725_5
  have hr := e_725_5
  linear_combination hr

theorem publicBatchWrapper86_f14149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 27) = a (.wire 72 31) * a (.virt 14320) := by
  have c44841 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.1
  have c44842 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44843 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_6
  simp only [← c44841, ← c44842, ← c44843] at e_725_6
  have hr := e_725_6
  linear_combination hr

theorem publicBatchWrapper86_f14150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 31) = a (.wire 72 31) * a (.virt 14321) := by
  have c44844 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44845 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44846 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_7
  simp only [← c44844, ← c44845, ← c44846] at e_725_7
  have hr := e_725_7
  linear_combination hr

theorem publicBatchWrapper86_f14151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 35) = a (.wire 72 31) * a (.virt 14322) := by
  have c44847 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44848 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44849 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_8
  simp only [← c44847, ← c44848, ← c44849] at e_725_8
  have hr := e_725_8
  linear_combination hr

theorem publicBatchWrapper86_f14152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 39) = a (.wire 72 31) * a (.virt 14323) := by
  have c44850 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44851 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44852 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_9
  simp only [← c44850, ← c44851, ← c44852] at e_725_9
  have hr := e_725_9
  linear_combination hr

theorem publicBatchWrapper86_f14153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 43) = a (.wire 72 31) * a (.virt 14324) := by
  have c44853 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44854 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44855 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_10
  simp only [← c44853, ← c44854, ← c44855] at e_725_10
  have hr := e_725_10
  linear_combination hr

theorem publicBatchWrapper86_f14154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 47) = a (.wire 72 31) * a (.virt 14325) := by
  have c44856 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44857 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44858 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_11
  simp only [← c44856, ← c44857, ← c44858] at e_725_11
  have hr := e_725_11
  linear_combination hr

theorem publicBatchWrapper86_f14155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 51) = a (.wire 72 31) * a (.virt 14326) := by
  have c44859 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44860 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44861 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_12
  simp only [← c44859, ← c44860, ← c44861] at e_725_12
  have hr := e_725_12
  linear_combination hr

theorem publicBatchWrapper86_f14156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 55) = a (.wire 72 31) * a (.virt 14327) := by
  have c44862 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44863 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44864 := (publicBatchWrapper86_copies1402 a h).1
  have e_725_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_13
  simp only [← c44862, ← c44863, ← c44864] at e_725_13
  have hr := e_725_13
  linear_combination hr

theorem publicBatchWrapper86_f14157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 59) = a (.wire 72 31) * a (.virt 14328) := by
  have c44865 := (publicBatchWrapper86_copies1402 a h).2.1
  have c44866 := (publicBatchWrapper86_copies1402 a h).2.2.1
  have c44867 := (publicBatchWrapper86_copies1402 a h).2.2.2.1
  have e_725_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_14
  simp only [← c44865, ← c44866, ← c44867] at e_725_14
  have hr := e_725_14
  linear_combination hr

theorem publicBatchWrapper86_f14158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 63) = a (.wire 72 31) * a (.virt 14329) := by
  have c44868 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.1
  have c44869 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.1
  have c44870 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.1
  have e_725_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_15
  simp only [← c44868, ← c44869, ← c44870] at e_725_15
  have hr := e_725_15
  linear_combination hr

theorem publicBatchWrapper86_f14159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 67) = a (.wire 72 31) * a (.virt 14330) := by
  have c44871 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.1
  have c44872 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.1
  have c44873 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.1
  have e_725_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_16
  simp only [← c44871, ← c44872, ← c44873] at e_725_16
  have hr := e_725_16
  linear_combination hr

theorem publicBatchWrapper86_f14160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 71) = a (.wire 72 31) * a (.virt 14331) := by
  have c44874 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44875 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44876 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_17
  simp only [← c44874, ← c44875, ← c44876] at e_725_17
  have hr := e_725_17
  linear_combination hr

theorem publicBatchWrapper86_f14161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 75) = a (.wire 72 31) * a (.virt 14332) := by
  have c44877 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44878 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44879 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_18
  simp only [← c44877, ← c44878, ← c44879] at e_725_18
  have hr := e_725_18
  linear_combination hr

theorem publicBatchWrapper86_f14162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 79) = a (.wire 72 31) * a (.virt 14333) := by
  have c44880 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44881 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44882 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_19
  simp only [← c44880, ← c44881, ← c44882] at e_725_19
  have hr := e_725_19
  linear_combination hr

theorem publicBatchWrapper86_f14163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 3) = a (.wire 72 31) * a (.virt 14334) := by
  have c44883 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44884 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44885 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_0
  simp only [← c44883, ← c44884, ← c44885] at e_726_0
  have hr := e_726_0
  linear_combination hr

theorem publicBatchWrapper86_f14164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 7) = a (.wire 72 31) * a (.virt 14335) := by
  have c44886 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44887 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44888 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_1
  simp only [← c44886, ← c44887, ← c44888] at e_726_1
  have hr := e_726_1
  linear_combination hr

theorem publicBatchWrapper86_f14165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 11) = a (.wire 72 31) * a (.virt 14336) := by
  have c44889 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44890 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44891 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_2
  simp only [← c44889, ← c44890, ← c44891] at e_726_2
  have hr := e_726_2
  linear_combination hr

theorem publicBatchWrapper86_f14166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 15) = a (.wire 72 31) * a (.virt 14337) := by
  have c44892 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44893 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44894 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_3
  simp only [← c44892, ← c44893, ← c44894] at e_726_3
  have hr := e_726_3
  linear_combination hr

theorem publicBatchWrapper86_f14167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 19) = a (.wire 72 31) * a (.virt 14338) := by
  have c44895 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44896 := (publicBatchWrapper86_copies1403 a h).1
  have c44897 := (publicBatchWrapper86_copies1403 a h).2.1
  have e_726_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_4
  simp only [← c44895, ← c44896, ← c44897] at e_726_4
  have hr := e_726_4
  linear_combination hr

theorem publicBatchWrapper86_f14168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 23) = a (.wire 72 31) * a (.virt 14339) := by
  have c44898 := (publicBatchWrapper86_copies1403 a h).2.2.1
  have c44899 := (publicBatchWrapper86_copies1403 a h).2.2.2.1
  have c44900 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.1
  have e_726_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_5
  simp only [← c44898, ← c44899, ← c44900] at e_726_5
  have hr := e_726_5
  linear_combination hr

theorem publicBatchWrapper86_f14169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 27) = a (.wire 72 31) * a (.virt 14340) := by
  have c44901 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.1
  have c44902 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.1
  have c44903 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.1
  have e_726_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_6
  simp only [← c44901, ← c44902, ← c44903] at e_726_6
  have hr := e_726_6
  linear_combination hr

theorem publicBatchWrapper86_f14170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 31) = a (.wire 72 31) * a (.virt 14341) := by
  have c44904 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.1
  have c44905 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.1
  have c44906 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_726_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_7
  simp only [← c44904, ← c44905, ← c44906] at e_726_7
  have hr := e_726_7
  linear_combination hr

theorem publicBatchWrapper86_f14171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 35) = a (.wire 72 31) * a (.virt 14342) := by
  have c44907 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44908 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44909 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_8
  simp only [← c44907, ← c44908, ← c44909] at e_726_8
  have hr := e_726_8
  linear_combination hr

theorem publicBatchWrapper86_f14172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 39) = a (.wire 72 31) * a (.virt 14343) := by
  have c44910 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44911 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44912 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_9
  simp only [← c44910, ← c44911, ← c44912] at e_726_9
  have hr := e_726_9
  linear_combination hr

theorem publicBatchWrapper86_f14173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 43) = a (.wire 72 31) * a (.virt 14344) := by
  have c44913 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44914 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44915 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_10
  simp only [← c44913, ← c44914, ← c44915] at e_726_10
  have hr := e_726_10
  linear_combination hr

theorem publicBatchWrapper86_f14174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 47) = a (.wire 72 31) * a (.virt 14345) := by
  have c44916 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44917 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44918 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_11
  simp only [← c44916, ← c44917, ← c44918] at e_726_11
  have hr := e_726_11
  linear_combination hr

theorem publicBatchWrapper86_f14175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 51) = a (.wire 72 31) * a (.virt 14346) := by
  have c44919 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44920 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44921 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_12
  simp only [← c44919, ← c44920, ← c44921] at e_726_12
  have hr := e_726_12
  linear_combination hr

theorem publicBatchWrapper86_f14176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 55) = a (.wire 72 31) * a (.virt 14347) := by
  have c44922 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44923 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44924 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_13
  simp only [← c44922, ← c44923, ← c44924] at e_726_13
  have hr := e_726_13
  linear_combination hr

theorem publicBatchWrapper86_f14177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 59) = a (.wire 72 31) * a (.virt 14348) := by
  have c44925 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44926 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44927 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_726_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_14
  simp only [← c44925, ← c44926, ← c44927] at e_726_14
  have hr := e_726_14
  linear_combination hr

theorem publicBatchWrapper86_f14178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 63) = a (.wire 72 31) * a (.virt 14349) := by
  have c44928 := (publicBatchWrapper86_copies1404 a h).1
  have c44929 := (publicBatchWrapper86_copies1404 a h).2.1
  have c44930 := (publicBatchWrapper86_copies1404 a h).2.2.1
  have e_726_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_15
  simp only [← c44928, ← c44929, ← c44930] at e_726_15
  have hr := e_726_15
  linear_combination hr

theorem publicBatchWrapper86_f14179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 67) = a (.wire 72 31) * a (.virt 14350) := by
  have c44931 := (publicBatchWrapper86_copies1404 a h).2.2.2.1
  have c44932 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.1
  have c44933 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.1
  have e_726_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_16
  simp only [← c44931, ← c44932, ← c44933] at e_726_16
  have hr := e_726_16
  linear_combination hr

theorem publicBatchWrapper86_f14180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 71) = a (.wire 72 31) * a (.virt 14351) := by
  have c44934 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.1
  have c44935 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.1
  have c44936 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.1
  have e_726_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_17
  simp only [← c44934, ← c44935, ← c44936] at e_726_17
  have hr := e_726_17
  linear_combination hr

theorem publicBatchWrapper86_f14181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 75) = a (.wire 72 31) * a (.virt 14352) := by
  have c44937 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.1
  have c44938 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44939 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_18
  simp only [← c44937, ← c44938, ← c44939] at e_726_18
  have hr := e_726_18
  linear_combination hr

theorem publicBatchWrapper86_f14182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 79) = a (.wire 72 31) * a (.virt 14353) := by
  have c44940 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44941 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44942 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_19
  simp only [← c44940, ← c44941, ← c44942] at e_726_19
  have hr := e_726_19
  linear_combination hr

theorem publicBatchWrapper86_f14183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 3) = a (.wire 72 31) * a (.virt 14354) := by
  have c44943 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44944 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44945 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_0
  simp only [← c44943, ← c44944, ← c44945] at e_727_0
  have hr := e_727_0
  linear_combination hr

theorem publicBatchWrapper86_f14184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 7) = a (.wire 72 31) * a (.virt 14355) := by
  have c44946 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44947 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44948 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_1
  simp only [← c44946, ← c44947, ← c44948] at e_727_1
  have hr := e_727_1
  linear_combination hr

theorem publicBatchWrapper86_f14185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 11) = a (.wire 72 31) * a (.virt 14356) := by
  have c44949 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44950 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44951 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_2
  simp only [← c44949, ← c44950, ← c44951] at e_727_2
  have hr := e_727_2
  linear_combination hr

theorem publicBatchWrapper86_f14186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 15) = a (.wire 72 31) * a (.virt 14357) := by
  have c44952 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44953 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44954 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_3
  simp only [← c44952, ← c44953, ← c44954] at e_727_3
  have hr := e_727_3
  linear_combination hr

theorem publicBatchWrapper86_f14187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 19) = a (.wire 72 31) * a (.virt 14358) := by
  have c44955 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44956 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44957 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_4
  simp only [← c44955, ← c44956, ← c44957] at e_727_4
  have hr := e_727_4
  linear_combination hr

theorem publicBatchWrapper86_f14188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 23) = a (.wire 72 31) * a (.virt 14359) := by
  have c44958 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44959 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44960 := (publicBatchWrapper86_copies1405 a h).1
  have e_727_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_5
  simp only [← c44958, ← c44959, ← c44960] at e_727_5
  have hr := e_727_5
  linear_combination hr

theorem publicBatchWrapper86_f14189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 27) = a (.wire 72 31) * a (.virt 14360) := by
  have c44961 := (publicBatchWrapper86_copies1405 a h).2.1
  have c44962 := (publicBatchWrapper86_copies1405 a h).2.2.1
  have c44963 := (publicBatchWrapper86_copies1405 a h).2.2.2.1
  have e_727_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_6
  simp only [← c44961, ← c44962, ← c44963] at e_727_6
  have hr := e_727_6
  linear_combination hr

theorem publicBatchWrapper86_f14190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 31) = a (.wire 72 31) * a (.virt 14361) := by
  have c44964 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.1
  have c44965 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.1
  have c44966 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.1
  have e_727_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_7
  simp only [← c44964, ← c44965, ← c44966] at e_727_7
  have hr := e_727_7
  linear_combination hr

theorem publicBatchWrapper86_f14191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 35) = a (.wire 72 31) * a (.virt 14362) := by
  have c44967 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.1
  have c44968 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.1
  have c44969 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.1
  have e_727_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_8
  simp only [← c44967, ← c44968, ← c44969] at e_727_8
  have hr := e_727_8
  linear_combination hr

theorem publicBatchWrapper86_f14192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 39) = a (.wire 72 31) * a (.virt 14363) := by
  have c44970 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44971 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44972 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_9
  simp only [← c44970, ← c44971, ← c44972] at e_727_9
  have hr := e_727_9
  linear_combination hr

theorem publicBatchWrapper86_f14193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 43) = a (.wire 72 31) * a (.virt 14364) := by
  have c44973 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44974 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44975 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_10
  simp only [← c44973, ← c44974, ← c44975] at e_727_10
  have hr := e_727_10
  linear_combination hr

theorem publicBatchWrapper86_f14194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 47) = a (.wire 72 31) * a (.virt 14365) := by
  have c44976 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44977 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44978 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_11
  simp only [← c44976, ← c44977, ← c44978] at e_727_11
  have hr := e_727_11
  linear_combination hr

theorem publicBatchWrapper86_f14195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 51) = a (.wire 72 31) * a (.virt 14366) := by
  have c44979 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44980 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44981 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_12
  simp only [← c44979, ← c44980, ← c44981] at e_727_12
  have hr := e_727_12
  linear_combination hr

theorem publicBatchWrapper86_f14196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 55) = a (.wire 72 31) * a (.virt 14367) := by
  have c44982 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44983 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44984 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_13
  simp only [← c44982, ← c44983, ← c44984] at e_727_13
  have hr := e_727_13
  linear_combination hr

theorem publicBatchWrapper86_f14197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 59) = a (.wire 72 31) * a (.virt 14368) := by
  have c44985 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44986 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44987 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_14
  simp only [← c44985, ← c44986, ← c44987] at e_727_14
  have hr := e_727_14
  linear_combination hr

theorem publicBatchWrapper86_f14198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 63) = a (.wire 72 31) * a (.virt 14369) := by
  have c44988 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44989 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44990 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_15
  simp only [← c44988, ← c44989, ← c44990] at e_727_15
  have hr := e_727_15
  linear_combination hr

theorem publicBatchWrapper86_f14199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 67) = a (.wire 72 67) * a (.virt 14410) := by
  have c44991 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44992 := (publicBatchWrapper86_copies1406 a h).1
  have c44993 := (publicBatchWrapper86_copies1406 a h).2.1
  have e_727_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_16
  simp only [← c44991, ← c44992, ← c44993] at e_727_16
  have hr := e_727_16
  linear_combination hr

theorem publicBatchWrapper86_f14200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 71) = a (.wire 72 67) * a (.virt 14411) := by
  have c44994 := (publicBatchWrapper86_copies1406 a h).2.2.1
  have c44995 := (publicBatchWrapper86_copies1406 a h).2.2.2.1
  have c44996 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.1
  have e_727_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_17
  simp only [← c44994, ← c44995, ← c44996] at e_727_17
  have hr := e_727_17
  linear_combination hr

theorem publicBatchWrapper86_f14201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 75) = a (.wire 72 67) * a (.virt 14412) := by
  have c44997 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.1
  have c44998 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.1
  have c44999 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.1
  have e_727_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_18
  simp only [← c44997, ← c44998, ← c44999] at e_727_18
  have hr := e_727_18
  linear_combination hr

theorem publicBatchWrapper86_f14202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 79) = a (.wire 72 67) * a (.virt 14413) := by
  have c45000 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.1
  have c45001 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.1
  have c45002 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_727_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_19
  simp only [← c45000, ← c45001, ← c45002] at e_727_19
  have hr := e_727_19
  linear_combination hr

theorem publicBatchWrapper86_f14203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 3) = a (.wire 72 67) * a (.virt 14414) := by
  have c45003 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45004 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45005 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_0
  simp only [← c45003, ← c45004, ← c45005] at e_728_0
  have hr := e_728_0
  linear_combination hr

theorem publicBatchWrapper86_f14204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 7) = a (.wire 72 67) * a (.virt 14415) := by
  have c45006 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45007 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45008 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_1
  simp only [← c45006, ← c45007, ← c45008] at e_728_1
  have hr := e_728_1
  linear_combination hr

theorem publicBatchWrapper86_f14205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 11) = a (.wire 72 67) * a (.virt 14416) := by
  have c45009 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45010 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45011 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_2
  simp only [← c45009, ← c45010, ← c45011] at e_728_2
  have hr := e_728_2
  linear_combination hr

theorem publicBatchWrapper86_f14206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 15) = a (.wire 72 67) * a (.virt 14417) := by
  have c45012 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45013 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45014 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_3
  simp only [← c45012, ← c45013, ← c45014] at e_728_3
  have hr := e_728_3
  linear_combination hr

theorem publicBatchWrapper86_f14207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 19) = a (.wire 72 67) * a (.virt 14418) := by
  have c45015 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45016 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45017 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_4
  simp only [← c45015, ← c45016, ← c45017] at e_728_4
  have hr := e_728_4
  linear_combination hr

theorem publicBatchWrapper86_f14208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 23) = a (.wire 72 67) * a (.virt 14419) := by
  have c45018 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45019 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45020 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_5
  simp only [← c45018, ← c45019, ← c45020] at e_728_5
  have hr := e_728_5
  linear_combination hr

theorem publicBatchWrapper86_f14209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 27) = a (.wire 72 67) * a (.virt 14420) := by
  have c45021 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45022 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45023 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_728_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_6
  simp only [← c45021, ← c45022, ← c45023] at e_728_6
  have hr := e_728_6
  linear_combination hr

theorem publicBatchWrapper86_f14210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 31) = a (.wire 72 67) * a (.virt 14421) := by
  have c45024 := (publicBatchWrapper86_copies1407 a h).1
  have c45025 := (publicBatchWrapper86_copies1407 a h).2.1
  have c45026 := (publicBatchWrapper86_copies1407 a h).2.2.1
  have e_728_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_7
  simp only [← c45024, ← c45025, ← c45026] at e_728_7
  have hr := e_728_7
  linear_combination hr

theorem publicBatchWrapper86_f14211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 35) = a (.wire 72 67) * a (.virt 14422) := by
  have c45027 := (publicBatchWrapper86_copies1407 a h).2.2.2.1
  have c45028 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.1
  have c45029 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.1
  have e_728_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_8
  simp only [← c45027, ← c45028, ← c45029] at e_728_8
  have hr := e_728_8
  linear_combination hr

theorem publicBatchWrapper86_f14212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 39) = a (.wire 72 67) * a (.virt 14423) := by
  have c45030 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.1
  have c45031 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.1
  have c45032 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.1
  have e_728_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_9
  simp only [← c45030, ← c45031, ← c45032] at e_728_9
  have hr := e_728_9
  linear_combination hr

theorem publicBatchWrapper86_f14213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 43) = a (.wire 72 67) * a (.virt 14424) := by
  have c45033 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.1
  have c45034 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45035 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_10
  simp only [← c45033, ← c45034, ← c45035] at e_728_10
  have hr := e_728_10
  linear_combination hr

theorem publicBatchWrapper86_f14214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 47) = a (.wire 72 67) * a (.virt 14425) := by
  have c45036 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45037 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45038 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_11
  simp only [← c45036, ← c45037, ← c45038] at e_728_11
  have hr := e_728_11
  linear_combination hr

theorem publicBatchWrapper86_f14215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 51) = a (.wire 72 67) * a (.virt 14426) := by
  have c45039 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45040 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45041 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_12
  simp only [← c45039, ← c45040, ← c45041] at e_728_12
  have hr := e_728_12
  linear_combination hr

theorem publicBatchWrapper86_f14216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 55) = a (.wire 72 67) * a (.virt 14427) := by
  have c45042 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45043 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45044 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_13
  simp only [← c45042, ← c45043, ← c45044] at e_728_13
  have hr := e_728_13
  linear_combination hr

theorem publicBatchWrapper86_f14217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 59) = a (.wire 72 67) * a (.virt 14428) := by
  have c45045 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45046 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45047 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_14
  simp only [← c45045, ← c45046, ← c45047] at e_728_14
  have hr := e_728_14
  linear_combination hr

theorem publicBatchWrapper86_f14218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 63) = a (.wire 72 67) * a (.virt 14429) := by
  have c45048 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45049 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45050 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_15
  simp only [← c45048, ← c45049, ← c45050] at e_728_15
  have hr := e_728_15
  linear_combination hr

theorem publicBatchWrapper86_f14219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 67) = a (.wire 72 67) * a (.virt 14430) := by
  have c45051 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45052 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45053 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_16
  simp only [← c45051, ← c45052, ← c45053] at e_728_16
  have hr := e_728_16
  linear_combination hr

theorem publicBatchWrapper86_f14220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 71) = a (.wire 72 67) * a (.virt 14431) := by
  have c45054 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45055 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45056 := (publicBatchWrapper86_copies1408 a h).1
  have e_728_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_17
  simp only [← c45054, ← c45055, ← c45056] at e_728_17
  have hr := e_728_17
  linear_combination hr

theorem publicBatchWrapper86_f14221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 75) = a (.wire 72 67) * a (.virt 14432) := by
  have c45057 := (publicBatchWrapper86_copies1408 a h).2.1
  have c45058 := (publicBatchWrapper86_copies1408 a h).2.2.1
  have c45059 := (publicBatchWrapper86_copies1408 a h).2.2.2.1
  have e_728_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_18
  simp only [← c45057, ← c45058, ← c45059] at e_728_18
  have hr := e_728_18
  linear_combination hr

theorem publicBatchWrapper86_f14222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 79) = a (.wire 72 67) * a (.virt 14433) := by
  have c45060 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.1
  have c45061 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.1
  have c45062 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.1
  have e_728_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_19
  simp only [← c45060, ← c45061, ← c45062] at e_728_19
  have hr := e_728_19
  linear_combination hr

theorem publicBatchWrapper86_f14223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 3) = a (.wire 72 67) * a (.virt 14434) := by
  have c45063 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.1
  have c45064 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.1
  have c45065 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.1
  have e_729_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_0
  simp only [← c45063, ← c45064, ← c45065] at e_729_0
  have hr := e_729_0
  linear_combination hr

theorem publicBatchWrapper86_f14224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 7) = a (.wire 72 67) * a (.virt 14435) := by
  have c45066 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45067 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45068 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_1
  simp only [← c45066, ← c45067, ← c45068] at e_729_1
  have hr := e_729_1
  linear_combination hr

theorem publicBatchWrapper86_f14225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 11) = a (.wire 72 67) * a (.virt 14436) := by
  have c45069 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45070 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45071 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_2
  simp only [← c45069, ← c45070, ← c45071] at e_729_2
  have hr := e_729_2
  linear_combination hr

theorem publicBatchWrapper86_f14226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 15) = a (.wire 72 67) * a (.virt 14437) := by
  have c45072 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45073 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45074 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_3
  simp only [← c45072, ← c45073, ← c45074] at e_729_3
  have hr := e_729_3
  linear_combination hr

theorem publicBatchWrapper86_f14227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 19) = a (.wire 72 67) * a (.virt 14438) := by
  have c45075 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45076 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45077 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_4
  simp only [← c45075, ← c45076, ← c45077] at e_729_4
  have hr := e_729_4
  linear_combination hr

theorem publicBatchWrapper86_f14228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 23) = a (.wire 72 67) * a (.virt 14439) := by
  have c45078 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45079 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45080 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_5
  simp only [← c45078, ← c45079, ← c45080] at e_729_5
  have hr := e_729_5
  linear_combination hr

theorem publicBatchWrapper86_f14229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 27) = a (.wire 72 67) * a (.virt 14440) := by
  have c45081 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45082 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45083 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_6
  simp only [← c45081, ← c45082, ← c45083] at e_729_6
  have hr := e_729_6
  linear_combination hr

theorem publicBatchWrapper86_f14230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 31) = a (.wire 72 67) * a (.virt 14441) := by
  have c45084 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45085 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45086 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_7
  simp only [← c45084, ← c45085, ← c45086] at e_729_7
  have hr := e_729_7
  linear_combination hr

theorem publicBatchWrapper86_f14231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 35) = a (.wire 72 67) * a (.virt 14442) := by
  have c45087 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45088 := (publicBatchWrapper86_copies1409 a h).1
  have c45089 := (publicBatchWrapper86_copies1409 a h).2.1
  have e_729_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_8
  simp only [← c45087, ← c45088, ← c45089] at e_729_8
  have hr := e_729_8
  linear_combination hr

theorem publicBatchWrapper86_f14232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 39) = a (.wire 72 67) * a (.virt 14443) := by
  have c45090 := (publicBatchWrapper86_copies1409 a h).2.2.1
  have c45091 := (publicBatchWrapper86_copies1409 a h).2.2.2.1
  have c45092 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.1
  have e_729_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_9
  simp only [← c45090, ← c45091, ← c45092] at e_729_9
  have hr := e_729_9
  linear_combination hr

theorem publicBatchWrapper86_f14233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 43) = a (.wire 72 67) * a (.virt 14444) := by
  have c45093 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.1
  have c45094 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.1
  have c45095 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.1
  have e_729_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_10
  simp only [← c45093, ← c45094, ← c45095] at e_729_10
  have hr := e_729_10
  linear_combination hr

theorem publicBatchWrapper86_f14234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 47) = a (.wire 72 67) * a (.virt 14445) := by
  have c45096 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.1
  have c45097 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.1
  have c45098 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_729_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_11
  simp only [← c45096, ← c45097, ← c45098] at e_729_11
  have hr := e_729_11
  linear_combination hr

theorem publicBatchWrapper86_f14235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 51) = a (.wire 72 67) * a (.virt 14446) := by
  have c45099 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45100 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45101 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_12
  simp only [← c45099, ← c45100, ← c45101] at e_729_12
  have hr := e_729_12
  linear_combination hr

theorem publicBatchWrapper86_f14236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 55) = a (.wire 72 67) * a (.virt 14447) := by
  have c45102 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45103 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45104 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_13
  simp only [← c45102, ← c45103, ← c45104] at e_729_13
  have hr := e_729_13
  linear_combination hr

theorem publicBatchWrapper86_f14237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 59) = a (.wire 72 67) * a (.virt 14448) := by
  have c45105 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45106 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45107 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_14
  simp only [← c45105, ← c45106, ← c45107] at e_729_14
  have hr := e_729_14
  linear_combination hr

theorem publicBatchWrapper86_f14238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 63) = a (.wire 72 67) * a (.virt 14449) := by
  have c45108 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45109 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45110 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_15
  simp only [← c45108, ← c45109, ← c45110] at e_729_15
  have hr := e_729_15
  linear_combination hr

theorem publicBatchWrapper86_f14239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 67) = a (.wire 72 67) * a (.virt 14450) := by
  have c45111 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45112 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45113 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_16
  simp only [← c45111, ← c45112, ← c45113] at e_729_16
  have hr := e_729_16
  linear_combination hr

theorem publicBatchWrapper86_f14240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 71) = a (.wire 72 67) * a (.virt 14451) := by
  have c45114 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45115 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45116 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_17
  simp only [← c45114, ← c45115, ← c45116] at e_729_17
  have hr := e_729_17
  linear_combination hr

theorem publicBatchWrapper86_f14241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 75) = a (.wire 72 67) * a (.virt 14452) := by
  have c45117 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45118 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45119 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_729_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_18
  simp only [← c45117, ← c45118, ← c45119] at e_729_18
  have hr := e_729_18
  linear_combination hr

theorem publicBatchWrapper86_f14242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 79) = a (.wire 72 67) * a (.virt 14453) := by
  have c45120 := (publicBatchWrapper86_copies1410 a h).1
  have c45121 := (publicBatchWrapper86_copies1410 a h).2.1
  have c45122 := (publicBatchWrapper86_copies1410 a h).2.2.1
  have e_729_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_19
  simp only [← c45120, ← c45121, ← c45122] at e_729_19
  have hr := e_729_19
  linear_combination hr

theorem publicBatchWrapper86_f14243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 3) = a (.wire 72 67) * a (.virt 14454) := by
  have c45123 := (publicBatchWrapper86_copies1410 a h).2.2.2.1
  have c45124 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.1
  have c45125 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.1
  have e_730_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_0
  simp only [← c45123, ← c45124, ← c45125] at e_730_0
  have hr := e_730_0
  linear_combination hr

theorem publicBatchWrapper86_f14244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 7) = a (.wire 72 67) * a (.virt 14455) := by
  have c45126 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.1
  have c45127 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.1
  have c45128 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.1
  have e_730_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_1
  simp only [← c45126, ← c45127, ← c45128] at e_730_1
  have hr := e_730_1
  linear_combination hr

theorem publicBatchWrapper86_f14245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 11) = a (.wire 72 67) * a (.virt 14456) := by
  have c45129 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.1
  have c45130 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45131 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_2
  simp only [← c45129, ← c45130, ← c45131] at e_730_2
  have hr := e_730_2
  linear_combination hr

theorem publicBatchWrapper86_f14246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 15) = a (.wire 72 67) * a (.virt 14457) := by
  have c45132 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45133 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45134 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_3
  simp only [← c45132, ← c45133, ← c45134] at e_730_3
  have hr := e_730_3
  linear_combination hr

theorem publicBatchWrapper86_f14247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 19) = a (.wire 72 67) * a (.virt 14458) := by
  have c45135 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45136 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45137 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_4
  simp only [← c45135, ← c45136, ← c45137] at e_730_4
  have hr := e_730_4
  linear_combination hr

theorem publicBatchWrapper86_f14248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 23) = a (.wire 72 67) * a (.virt 14459) := by
  have c45138 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45139 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45140 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_5
  simp only [← c45138, ← c45139, ← c45140] at e_730_5
  have hr := e_730_5
  linear_combination hr

theorem publicBatchWrapper86_f14249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 27) = a (.wire 72 67) * a (.virt 14460) := by
  have c45141 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45142 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45143 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_6
  simp only [← c45141, ← c45142, ← c45143] at e_730_6
  have hr := e_730_6
  linear_combination hr

theorem publicBatchWrapper86_f14250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 31) = a (.wire 72 67) * a (.virt 14461) := by
  have c45144 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45145 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45146 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_7
  simp only [← c45144, ← c45145, ← c45146] at e_730_7
  have hr := e_730_7
  linear_combination hr

theorem publicBatchWrapper86_f14251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 35) = a (.wire 72 67) * a (.virt 14462) := by
  have c45147 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45148 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45149 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_8
  simp only [← c45147, ← c45148, ← c45149] at e_730_8
  have hr := e_730_8
  linear_combination hr

theorem publicBatchWrapper86_f14252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 39) = a (.wire 72 67) * a (.virt 14463) := by
  have c45150 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45151 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45152 := (publicBatchWrapper86_copies1411 a h).1
  have e_730_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_9
  simp only [← c45150, ← c45151, ← c45152] at e_730_9
  have hr := e_730_9
  linear_combination hr

theorem publicBatchWrapper86_f14253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 43) = a (.wire 72 67) * a (.virt 14464) := by
  have c45153 := (publicBatchWrapper86_copies1411 a h).2.1
  have c45154 := (publicBatchWrapper86_copies1411 a h).2.2.1
  have c45155 := (publicBatchWrapper86_copies1411 a h).2.2.2.1
  have e_730_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_10
  simp only [← c45153, ← c45154, ← c45155] at e_730_10
  have hr := e_730_10
  linear_combination hr

theorem publicBatchWrapper86_f14254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 47) = a (.wire 72 67) * a (.virt 14465) := by
  have c45156 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.1
  have c45157 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.1
  have c45158 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.1
  have e_730_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_11
  simp only [← c45156, ← c45157, ← c45158] at e_730_11
  have hr := e_730_11
  linear_combination hr

theorem publicBatchWrapper86_f14255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 51) = a (.wire 72 67) * a (.virt 14466) := by
  have c45159 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.1
  have c45160 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.1
  have c45161 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.1
  have e_730_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_12
  simp only [← c45159, ← c45160, ← c45161] at e_730_12
  have hr := e_730_12
  linear_combination hr

theorem publicBatchWrapper86_f14256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 55) = a (.wire 72 67) * a (.virt 14467) := by
  have c45162 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45163 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45164 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_13
  simp only [← c45162, ← c45163, ← c45164] at e_730_13
  have hr := e_730_13
  linear_combination hr

theorem publicBatchWrapper86_f14257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 59) = a (.wire 72 67) * a (.virt 14468) := by
  have c45165 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45166 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45167 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_14
  simp only [← c45165, ← c45166, ← c45167] at e_730_14
  have hr := e_730_14
  linear_combination hr

theorem publicBatchWrapper86_f14258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 63) = a (.wire 72 67) * a (.virt 14469) := by
  have c45168 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45169 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45170 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_15
  simp only [← c45168, ← c45169, ← c45170] at e_730_15
  have hr := e_730_15
  linear_combination hr

theorem publicBatchWrapper86_f14259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 67) = a (.wire 72 67) * a (.virt 14470) := by
  have c45171 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45172 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45173 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_16
  simp only [← c45171, ← c45172, ← c45173] at e_730_16
  have hr := e_730_16
  linear_combination hr

theorem publicBatchWrapper86_f14260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 71) = a (.wire 72 67) * a (.virt 14471) := by
  have c45174 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45175 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45176 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_17
  simp only [← c45174, ← c45175, ← c45176] at e_730_17
  have hr := e_730_17
  linear_combination hr

theorem publicBatchWrapper86_f14261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 75) = a (.wire 72 67) * a (.virt 14472) := by
  have c45177 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45178 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45179 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_18
  simp only [← c45177, ← c45178, ← c45179] at e_730_18
  have hr := e_730_18
  linear_combination hr

theorem publicBatchWrapper86_f14262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 79) = a (.wire 72 67) * a (.virt 14473) := by
  have c45180 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45181 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45182 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_19
  simp only [← c45180, ← c45181, ← c45182] at e_730_19
  have hr := e_730_19
  linear_combination hr

theorem publicBatchWrapper86_f14263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 3) = a (.wire 72 67) * a (.virt 14474) := by
  have c45183 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45184 := (publicBatchWrapper86_copies1412 a h).1
  have c45185 := (publicBatchWrapper86_copies1412 a h).2.1
  have e_731_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_0
  simp only [← c45183, ← c45184, ← c45185] at e_731_0
  have hr := e_731_0
  linear_combination hr

theorem publicBatchWrapper86_f14264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 7) = a (.wire 72 67) * a (.virt 14475) := by
  have c45186 := (publicBatchWrapper86_copies1412 a h).2.2.1
  have c45187 := (publicBatchWrapper86_copies1412 a h).2.2.2.1
  have c45188 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.1
  have e_731_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_1
  simp only [← c45186, ← c45187, ← c45188] at e_731_1
  have hr := e_731_1
  linear_combination hr

theorem publicBatchWrapper86_f14265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 11) = a (.wire 72 67) * a (.virt 14476) := by
  have c45189 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.1
  have c45190 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.1
  have c45191 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.1
  have e_731_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_2
  simp only [← c45189, ← c45190, ← c45191] at e_731_2
  have hr := e_731_2
  linear_combination hr

theorem publicBatchWrapper86_f14266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 15) = a (.wire 72 67) * a (.virt 14477) := by
  have c45192 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.1
  have c45193 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.1
  have c45194 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_731_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_3
  simp only [← c45192, ← c45193, ← c45194] at e_731_3
  have hr := e_731_3
  linear_combination hr

theorem publicBatchWrapper86_f14267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 19) = a (.wire 72 67) * a (.virt 14478) := by
  have c45195 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45196 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45197 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_4
  simp only [← c45195, ← c45196, ← c45197] at e_731_4
  have hr := e_731_4
  linear_combination hr

theorem publicBatchWrapper86_f14268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 23) = a (.wire 72 67) * a (.virt 14479) := by
  have c45198 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45199 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45200 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_5
  simp only [← c45198, ← c45199, ← c45200] at e_731_5
  have hr := e_731_5
  linear_combination hr

theorem publicBatchWrapper86_f14269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 27) = a (.wire 72 67) * a (.virt 14480) := by
  have c45201 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45202 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45203 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_6
  simp only [← c45201, ← c45202, ← c45203] at e_731_6
  have hr := e_731_6
  linear_combination hr

theorem publicBatchWrapper86_f14270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 31) = a (.wire 72 67) * a (.virt 14481) := by
  have c45204 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45205 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45206 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_7
  simp only [← c45204, ← c45205, ← c45206] at e_731_7
  have hr := e_731_7
  linear_combination hr

theorem publicBatchWrapper86_f14271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 35) = a (.wire 72 67) * a (.virt 14482) := by
  have c45207 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45208 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45209 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_8
  simp only [← c45207, ← c45208, ← c45209] at e_731_8
  have hr := e_731_8
  linear_combination hr

theorem publicBatchWrapper86_f14272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 39) = a (.wire 72 67) * a (.virt 14483) := by
  have c45210 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45211 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45212 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_9
  simp only [← c45210, ← c45211, ← c45212] at e_731_9
  have hr := e_731_9
  linear_combination hr

theorem publicBatchWrapper86_f14273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 43) = a (.wire 72 67) * a (.virt 14484) := by
  have c45213 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45214 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45215 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_731_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_10
  simp only [← c45213, ← c45214, ← c45215] at e_731_10
  have hr := e_731_10
  linear_combination hr

theorem publicBatchWrapper86_f14274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 47) = a (.wire 72 67) * a (.virt 14485) := by
  have c45216 := (publicBatchWrapper86_copies1413 a h).1
  have c45217 := (publicBatchWrapper86_copies1413 a h).2.1
  have c45218 := (publicBatchWrapper86_copies1413 a h).2.2.1
  have e_731_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_11
  simp only [← c45216, ← c45217, ← c45218] at e_731_11
  have hr := e_731_11
  linear_combination hr

theorem publicBatchWrapper86_f14275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 51) = a (.wire 72 67) * a (.virt 14486) := by
  have c45219 := (publicBatchWrapper86_copies1413 a h).2.2.2.1
  have c45220 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.1
  have c45221 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.1
  have e_731_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_12
  simp only [← c45219, ← c45220, ← c45221] at e_731_12
  have hr := e_731_12
  linear_combination hr

theorem publicBatchWrapper86_f14276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 55) = a (.wire 72 67) * a (.virt 14487) := by
  have c45222 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.1
  have c45223 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.1
  have c45224 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.1
  have e_731_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_13
  simp only [← c45222, ← c45223, ← c45224] at e_731_13
  have hr := e_731_13
  linear_combination hr

theorem publicBatchWrapper86_f14277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 59) = a (.wire 72 67) * a (.virt 14488) := by
  have c45225 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.1
  have c45226 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45227 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_14
  simp only [← c45225, ← c45226, ← c45227] at e_731_14
  have hr := e_731_14
  linear_combination hr

theorem publicBatchWrapper86_f14278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 63) = a (.wire 72 67) * a (.virt 14489) := by
  have c45228 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45229 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45230 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_15
  simp only [← c45228, ← c45229, ← c45230] at e_731_15
  have hr := e_731_15
  linear_combination hr

theorem publicBatchWrapper86_f14279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 67) = a (.wire 72 67) * a (.virt 14490) := by
  have c45231 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45232 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45233 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_16
  simp only [← c45231, ← c45232, ← c45233] at e_731_16
  have hr := e_731_16
  linear_combination hr

theorem publicBatchWrapper86_f14280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 71) = a (.wire 72 67) * a (.virt 14491) := by
  have c45234 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45235 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45236 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_17
  simp only [← c45234, ← c45235, ← c45236] at e_731_17
  have hr := e_731_17
  linear_combination hr

theorem publicBatchWrapper86_f14281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 75) = a (.wire 72 67) * a (.virt 14492) := by
  have c45237 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45238 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45239 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_18
  simp only [← c45237, ← c45238, ← c45239] at e_731_18
  have hr := e_731_18
  linear_combination hr

theorem publicBatchWrapper86_f14282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 79) = a (.wire 72 67) * a (.virt 14493) := by
  have c45240 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45241 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45242 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_19
  simp only [← c45240, ← c45241, ← c45242] at e_731_19
  have hr := e_731_19
  linear_combination hr

theorem publicBatchWrapper86_f14283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 3) = a (.wire 72 67) * a (.virt 14494) := by
  have c45243 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45244 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45245 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_0
  simp only [← c45243, ← c45244, ← c45245] at e_732_0
  have hr := e_732_0
  linear_combination hr

theorem publicBatchWrapper86_f14284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 7) = a (.wire 72 67) * a (.virt 14495) := by
  have c45246 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45247 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45248 := (publicBatchWrapper86_copies1414 a h).1
  have e_732_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_1
  simp only [← c45246, ← c45247, ← c45248] at e_732_1
  have hr := e_732_1
  linear_combination hr

theorem publicBatchWrapper86_f14285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 11) = a (.wire 72 67) * a (.virt 14496) := by
  have c45249 := (publicBatchWrapper86_copies1414 a h).2.1
  have c45250 := (publicBatchWrapper86_copies1414 a h).2.2.1
  have c45251 := (publicBatchWrapper86_copies1414 a h).2.2.2.1
  have e_732_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_2
  simp only [← c45249, ← c45250, ← c45251] at e_732_2
  have hr := e_732_2
  linear_combination hr

theorem publicBatchWrapper86_f14286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 15) = a (.wire 72 67) * a (.virt 14497) := by
  have c45252 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.1
  have c45253 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.1
  have c45254 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.1
  have e_732_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_3
  simp only [← c45252, ← c45253, ← c45254] at e_732_3
  have hr := e_732_3
  linear_combination hr

theorem publicBatchWrapper86_f14287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 19) = a (.wire 72 67) * a (.virt 14498) := by
  have c45255 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.1
  have c45256 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.1
  have c45257 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.1
  have e_732_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_4
  simp only [← c45255, ← c45256, ← c45257] at e_732_4
  have hr := e_732_4
  linear_combination hr

theorem publicBatchWrapper86_f14288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 23) = a (.wire 72 67) * a (.virt 14499) := by
  have c45258 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45259 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45260 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_5
  simp only [← c45258, ← c45259, ← c45260] at e_732_5
  have hr := e_732_5
  linear_combination hr

theorem publicBatchWrapper86_f14289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 27) = a (.wire 72 67) * a (.virt 14500) := by
  have c45261 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45262 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45263 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_6
  simp only [← c45261, ← c45262, ← c45263] at e_732_6
  have hr := e_732_6
  linear_combination hr

theorem publicBatchWrapper86_f14290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 31) = a (.wire 72 67) * a (.virt 14501) := by
  have c45264 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45265 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45266 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_7
  simp only [← c45264, ← c45265, ← c45266] at e_732_7
  have hr := e_732_7
  linear_combination hr

theorem publicBatchWrapper86_f14291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 35) = a (.wire 72 67) * a (.virt 14502) := by
  have c45267 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45268 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45269 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_8
  simp only [← c45267, ← c45268, ← c45269] at e_732_8
  have hr := e_732_8
  linear_combination hr

theorem publicBatchWrapper86_f14292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 39) = a (.wire 72 67) * a (.virt 14503) := by
  have c45270 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45271 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45272 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_9
  simp only [← c45270, ← c45271, ← c45272] at e_732_9
  have hr := e_732_9
  linear_combination hr

theorem publicBatchWrapper86_f14293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 43) = a (.wire 72 67) * a (.virt 14504) := by
  have c45273 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45274 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45275 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_10
  simp only [← c45273, ← c45274, ← c45275] at e_732_10
  have hr := e_732_10
  linear_combination hr

theorem publicBatchWrapper86_f14294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 47) = a (.wire 72 67) * a (.virt 14505) := by
  have c45276 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45277 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45278 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_11
  simp only [← c45276, ← c45277, ← c45278] at e_732_11
  have hr := e_732_11
  linear_combination hr

theorem publicBatchWrapper86_f14295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 51) = a (.wire 72 67) * a (.virt 14506) := by
  have c45279 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45280 := (publicBatchWrapper86_copies1415 a h).1
  have c45281 := (publicBatchWrapper86_copies1415 a h).2.1
  have e_732_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_12
  simp only [← c45279, ← c45280, ← c45281] at e_732_12
  have hr := e_732_12
  linear_combination hr

theorem publicBatchWrapper86_f14296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 55) = a (.wire 72 67) * a (.virt 14507) := by
  have c45282 := (publicBatchWrapper86_copies1415 a h).2.2.1
  have c45283 := (publicBatchWrapper86_copies1415 a h).2.2.2.1
  have c45284 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.1
  have e_732_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_13
  simp only [← c45282, ← c45283, ← c45284] at e_732_13
  have hr := e_732_13
  linear_combination hr

theorem publicBatchWrapper86_f14297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 59) = a (.wire 72 67) * a (.virt 14508) := by
  have c45285 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.1
  have c45286 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.1
  have c45287 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.1
  have e_732_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_14
  simp only [← c45285, ← c45286, ← c45287] at e_732_14
  have hr := e_732_14
  linear_combination hr

theorem publicBatchWrapper86_f14298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 63) = a (.wire 72 67) * a (.virt 14509) := by
  have c45288 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.1
  have c45289 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.1
  have c45290 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_732_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_15
  simp only [← c45288, ← c45289, ← c45290] at e_732_15
  have hr := e_732_15
  linear_combination hr

theorem publicBatchWrapper86_f14299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 67) = a (.wire 72 67) * a (.virt 14510) := by
  have c45291 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45292 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45293 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_16
  simp only [← c45291, ← c45292, ← c45293] at e_732_16
  have hr := e_732_16
  linear_combination hr

theorem publicBatchWrapper86_f14300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 71) = a (.wire 72 67) * a (.virt 14511) := by
  have c45294 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45295 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45296 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_17
  simp only [← c45294, ← c45295, ← c45296] at e_732_17
  have hr := e_732_17
  linear_combination hr

theorem publicBatchWrapper86_f14301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 75) = a (.wire 72 67) * a (.virt 14512) := by
  have c45297 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45298 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45299 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_18
  simp only [← c45297, ← c45298, ← c45299] at e_732_18
  have hr := e_732_18
  linear_combination hr

theorem publicBatchWrapper86_f14302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 79) = a (.wire 72 67) * a (.virt 14513) := by
  have c45300 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45301 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45302 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_19
  simp only [← c45300, ← c45301, ← c45302] at e_732_19
  have hr := e_732_19
  linear_combination hr

theorem publicBatchWrapper86_f14303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 3) = a (.wire 72 67) * a (.virt 14514) := by
  have c45303 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45304 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45305 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_0
  simp only [← c45303, ← c45304, ← c45305] at e_733_0
  have hr := e_733_0
  linear_combination hr

theorem publicBatchWrapper86_f14304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 7) = a (.wire 72 67) * a (.virt 14515) := by
  have c45306 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45307 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45308 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_1
  simp only [← c45306, ← c45307, ← c45308] at e_733_1
  have hr := e_733_1
  linear_combination hr

theorem publicBatchWrapper86_f14305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 11) = a (.wire 72 67) * a (.virt 14516) := by
  have c45309 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45310 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45311 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_733_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_2
  simp only [← c45309, ← c45310, ← c45311] at e_733_2
  have hr := e_733_2
  linear_combination hr

theorem publicBatchWrapper86_f14306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 15) = a (.wire 72 67) * a (.virt 14517) := by
  have c45312 := (publicBatchWrapper86_copies1416 a h).1
  have c45313 := (publicBatchWrapper86_copies1416 a h).2.1
  have c45314 := (publicBatchWrapper86_copies1416 a h).2.2.1
  have e_733_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_3
  simp only [← c45312, ← c45313, ← c45314] at e_733_3
  have hr := e_733_3
  linear_combination hr

theorem publicBatchWrapper86_f14307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 19) = a (.wire 72 67) * a (.virt 14518) := by
  have c45315 := (publicBatchWrapper86_copies1416 a h).2.2.2.1
  have c45316 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.1
  have c45317 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.1
  have e_733_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_4
  simp only [← c45315, ← c45316, ← c45317] at e_733_4
  have hr := e_733_4
  linear_combination hr

theorem publicBatchWrapper86_f14308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 23) = a (.wire 72 67) * a (.virt 14519) := by
  have c45318 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.1
  have c45319 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.1
  have c45320 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.1
  have e_733_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_5
  simp only [← c45318, ← c45319, ← c45320] at e_733_5
  have hr := e_733_5
  linear_combination hr

theorem publicBatchWrapper86_f14309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 27) = a (.wire 72 67) * a (.virt 14520) := by
  have c45321 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.1
  have c45322 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45323 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_6
  simp only [← c45321, ← c45322, ← c45323] at e_733_6
  have hr := e_733_6
  linear_combination hr

theorem publicBatchWrapper86_f14310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 31) = a (.wire 72 67) * a (.virt 14521) := by
  have c45324 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45325 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45326 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_7
  simp only [← c45324, ← c45325, ← c45326] at e_733_7
  have hr := e_733_7
  linear_combination hr

theorem publicBatchWrapper86_f14311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 35) = a (.wire 72 67) * a (.virt 14522) := by
  have c45327 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45328 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45329 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_8
  simp only [← c45327, ← c45328, ← c45329] at e_733_8
  have hr := e_733_8
  linear_combination hr

theorem publicBatchWrapper86_f14312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 39) = a (.wire 72 67) * a (.virt 14523) := by
  have c45330 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45331 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45332 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_9
  simp only [← c45330, ← c45331, ← c45332] at e_733_9
  have hr := e_733_9
  linear_combination hr

theorem publicBatchWrapper86_f14313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 43) = a (.wire 72 67) * a (.virt 14524) := by
  have c45333 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45334 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45335 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_10
  simp only [← c45333, ← c45334, ← c45335] at e_733_10
  have hr := e_733_10
  linear_combination hr

theorem publicBatchWrapper86_f14314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 47) = a (.wire 72 67) * a (.virt 14525) := by
  have c45336 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45337 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45338 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_11
  simp only [← c45336, ← c45337, ← c45338] at e_733_11
  have hr := e_733_11
  linear_combination hr

theorem publicBatchWrapper86_f14315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 51) = a (.wire 72 67) * a (.virt 14526) := by
  have c45339 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45340 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45341 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_12
  simp only [← c45339, ← c45340, ← c45341] at e_733_12
  have hr := e_733_12
  linear_combination hr

theorem publicBatchWrapper86_f14316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 55) = a (.wire 72 67) * a (.virt 14527) := by
  have c45342 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45343 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45344 := (publicBatchWrapper86_copies1417 a h).1
  have e_733_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_13
  simp only [← c45342, ← c45343, ← c45344] at e_733_13
  have hr := e_733_13
  linear_combination hr

theorem publicBatchWrapper86_f14317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 59) = a (.wire 72 67) * a (.virt 14528) := by
  have c45345 := (publicBatchWrapper86_copies1417 a h).2.1
  have c45346 := (publicBatchWrapper86_copies1417 a h).2.2.1
  have c45347 := (publicBatchWrapper86_copies1417 a h).2.2.2.1
  have e_733_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_14
  simp only [← c45345, ← c45346, ← c45347] at e_733_14
  have hr := e_733_14
  linear_combination hr

theorem publicBatchWrapper86_f14318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 63) = a (.wire 72 67) * a (.virt 14529) := by
  have c45348 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.1
  have c45349 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.1
  have c45350 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.1
  have e_733_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_15
  simp only [← c45348, ← c45349, ← c45350] at e_733_15
  have hr := e_733_15
  linear_combination hr

theorem publicBatchWrapper86_f14319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 67) = a (.wire 72 67) * a (.virt 14530) := by
  have c45351 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.1
  have c45352 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.1
  have c45353 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.1
  have e_733_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_16
  simp only [← c45351, ← c45352, ← c45353] at e_733_16
  have hr := e_733_16
  linear_combination hr

theorem publicBatchWrapper86_f14320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 71) = a (.wire 72 67) * a (.virt 14531) := by
  have c45354 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45355 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45356 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_17
  simp only [← c45354, ← c45355, ← c45356] at e_733_17
  have hr := e_733_17
  linear_combination hr

theorem publicBatchWrapper86_f14321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 75) = a (.wire 72 67) * a (.virt 14532) := by
  have c45357 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45358 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45359 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_18
  simp only [← c45357, ← c45358, ← c45359] at e_733_18
  have hr := e_733_18
  linear_combination hr

theorem publicBatchWrapper86_f14322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 79) = a (.wire 72 67) * a (.virt 14533) := by
  have c45360 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45361 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45362 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_19
  simp only [← c45360, ← c45361, ← c45362] at e_733_19
  have hr := e_733_19
  linear_combination hr

theorem publicBatchWrapper86_f14323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 3) = a (.wire 72 67) * a (.virt 14534) := by
  have c45363 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45364 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45365 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_0
  simp only [← c45363, ← c45364, ← c45365] at e_734_0
  have hr := e_734_0
  linear_combination hr

theorem publicBatchWrapper86_f14324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 7) = a (.wire 72 67) * a (.virt 14535) := by
  have c45366 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45367 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45368 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_1
  simp only [← c45366, ← c45367, ← c45368] at e_734_1
  have hr := e_734_1
  linear_combination hr

theorem publicBatchWrapper86_f14325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 11) = a (.wire 72 67) * a (.virt 14536) := by
  have c45369 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45370 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45371 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_2
  simp only [← c45369, ← c45370, ← c45371] at e_734_2
  have hr := e_734_2
  linear_combination hr

theorem publicBatchWrapper86_f14326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 15) = a (.wire 72 67) * a (.virt 14537) := by
  have c45372 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45373 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45374 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_3
  simp only [← c45372, ← c45373, ← c45374] at e_734_3
  have hr := e_734_3
  linear_combination hr

theorem publicBatchWrapper86_f14327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 19) = a (.wire 72 67) * a (.virt 14538) := by
  have c45375 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45376 := (publicBatchWrapper86_copies1418 a h).1
  have c45377 := (publicBatchWrapper86_copies1418 a h).2.1
  have e_734_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_4
  simp only [← c45375, ← c45376, ← c45377] at e_734_4
  have hr := e_734_4
  linear_combination hr

theorem publicBatchWrapper86_f14328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 23) = a (.wire 72 67) * a (.virt 14539) := by
  have c45378 := (publicBatchWrapper86_copies1418 a h).2.2.1
  have c45379 := (publicBatchWrapper86_copies1418 a h).2.2.2.1
  have c45380 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.1
  have e_734_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_5
  simp only [← c45378, ← c45379, ← c45380] at e_734_5
  have hr := e_734_5
  linear_combination hr

theorem publicBatchWrapper86_f14329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 27) = a (.wire 72 67) * a (.virt 14540) := by
  have c45381 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.1
  have c45382 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.1
  have c45383 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.1
  have e_734_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_6
  simp only [← c45381, ← c45382, ← c45383] at e_734_6
  have hr := e_734_6
  linear_combination hr

theorem publicBatchWrapper86_f14330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 31) = a (.wire 72 67) * a (.virt 14541) := by
  have c45384 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.1
  have c45385 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.1
  have c45386 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_734_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_7
  simp only [← c45384, ← c45385, ← c45386] at e_734_7
  have hr := e_734_7
  linear_combination hr

theorem publicBatchWrapper86_f14331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 35) = a (.wire 72 67) * a (.virt 14542) := by
  have c45387 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45388 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45389 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_8
  simp only [← c45387, ← c45388, ← c45389] at e_734_8
  have hr := e_734_8
  linear_combination hr

theorem publicBatchWrapper86_f14332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 39) = a (.wire 72 67) * a (.virt 14543) := by
  have c45390 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45391 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45392 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_9
  simp only [← c45390, ← c45391, ← c45392] at e_734_9
  have hr := e_734_9
  linear_combination hr

theorem publicBatchWrapper86_f14333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 43) = a (.wire 72 67) * a (.virt 14544) := by
  have c45393 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45394 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45395 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_10
  simp only [← c45393, ← c45394, ← c45395] at e_734_10
  have hr := e_734_10
  linear_combination hr

theorem publicBatchWrapper86_f14334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 47) = a (.wire 72 67) * a (.virt 14545) := by
  have c45396 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45397 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45398 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_11
  simp only [← c45396, ← c45397, ← c45398] at e_734_11
  have hr := e_734_11
  linear_combination hr

theorem publicBatchWrapper86_f14335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 51) = a (.wire 72 67) * a (.virt 14546) := by
  have c45399 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45400 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45401 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_12
  simp only [← c45399, ← c45400, ← c45401] at e_734_12
  have hr := e_734_12
  linear_combination hr

theorem publicBatchWrapper86_f14336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 55) = a (.wire 72 67) * a (.virt 14547) := by
  have c45402 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45403 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45404 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_13
  simp only [← c45402, ← c45403, ← c45404] at e_734_13
  have hr := e_734_13
  linear_combination hr

theorem publicBatchWrapper86_f14337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 59) = a (.wire 72 67) * a (.virt 14548) := by
  have c45405 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45406 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45407 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_734_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_14
  simp only [← c45405, ← c45406, ← c45407] at e_734_14
  have hr := e_734_14
  linear_combination hr

theorem publicBatchWrapper86_f14338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 63) = a (.wire 72 67) * a (.virt 14549) := by
  have c45408 := (publicBatchWrapper86_copies1419 a h).1
  have c45409 := (publicBatchWrapper86_copies1419 a h).2.1
  have c45410 := (publicBatchWrapper86_copies1419 a h).2.2.1
  have e_734_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_15
  simp only [← c45408, ← c45409, ← c45410] at e_734_15
  have hr := e_734_15
  linear_combination hr

theorem publicBatchWrapper86_f14339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 67) = a (.wire 72 67) * a (.virt 14550) := by
  have c45411 := (publicBatchWrapper86_copies1419 a h).2.2.2.1
  have c45412 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.1
  have c45413 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.1
  have e_734_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_16
  simp only [← c45411, ← c45412, ← c45413] at e_734_16
  have hr := e_734_16
  linear_combination hr

theorem publicBatchWrapper86_f14340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 71) = a (.wire 72 67) * a (.virt 14551) := by
  have c45414 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.1
  have c45415 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.1
  have c45416 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.1
  have e_734_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_17
  simp only [← c45414, ← c45415, ← c45416] at e_734_17
  have hr := e_734_17
  linear_combination hr

theorem publicBatchWrapper86_f14341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 75) = a (.wire 72 67) * a (.virt 14552) := by
  have c45417 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.1
  have c45418 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45419 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_18
  simp only [← c45417, ← c45418, ← c45419] at e_734_18
  have hr := e_734_18
  linear_combination hr

theorem publicBatchWrapper86_f14342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 79) = a (.wire 72 67) * a (.virt 14553) := by
  have c45420 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45421 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45422 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_19
  simp only [← c45420, ← c45421, ← c45422] at e_734_19
  have hr := e_734_19
  linear_combination hr

theorem publicBatchWrapper86_f14343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 3) = a (.wire 72 67) * a (.virt 14554) := by
  have c45423 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45424 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45425 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_0
  simp only [← c45423, ← c45424, ← c45425] at e_735_0
  have hr := e_735_0
  linear_combination hr

theorem publicBatchWrapper86_f14344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 7) = a (.wire 72 67) * a (.virt 14555) := by
  have c45426 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45427 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45428 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_1
  simp only [← c45426, ← c45427, ← c45428] at e_735_1
  have hr := e_735_1
  linear_combination hr

theorem publicBatchWrapper86_f14345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 11) = a (.wire 72 67) * a (.virt 14556) := by
  have c45429 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45430 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45431 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_2
  simp only [← c45429, ← c45430, ← c45431] at e_735_2
  have hr := e_735_2
  linear_combination hr

theorem publicBatchWrapper86_f14346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 15) = a (.wire 72 67) * a (.virt 14557) := by
  have c45432 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45433 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45434 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_3
  simp only [← c45432, ← c45433, ← c45434] at e_735_3
  have hr := e_735_3
  linear_combination hr

theorem publicBatchWrapper86_f14347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 19) = a (.wire 72 67) * a (.virt 14558) := by
  have c45435 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45436 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45437 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_4
  simp only [← c45435, ← c45436, ← c45437] at e_735_4
  have hr := e_735_4
  linear_combination hr

theorem publicBatchWrapper86_f14348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 23) = a (.wire 72 67) * a (.virt 14559) := by
  have c45438 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45439 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45440 := (publicBatchWrapper86_copies1420 a h).1
  have e_735_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_5
  simp only [← c45438, ← c45439, ← c45440] at e_735_5
  have hr := e_735_5
  linear_combination hr

theorem publicBatchWrapper86_f14349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 27) = a (.wire 72 67) * a (.virt 14560) := by
  have c45441 := (publicBatchWrapper86_copies1420 a h).2.1
  have c45442 := (publicBatchWrapper86_copies1420 a h).2.2.1
  have c45443 := (publicBatchWrapper86_copies1420 a h).2.2.2.1
  have e_735_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_6
  simp only [← c45441, ← c45442, ← c45443] at e_735_6
  have hr := e_735_6
  linear_combination hr

theorem publicBatchWrapper86_f14350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 31) = a (.wire 72 67) * a (.virt 14561) := by
  have c45444 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.1
  have c45445 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.1
  have c45446 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.1
  have e_735_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_7
  simp only [← c45444, ← c45445, ← c45446] at e_735_7
  have hr := e_735_7
  linear_combination hr

theorem publicBatchWrapper86_f14351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 35) = a (.wire 72 67) * a (.virt 14562) := by
  have c45447 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.1
  have c45448 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.1
  have c45449 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.1
  have e_735_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_8
  simp only [← c45447, ← c45448, ← c45449] at e_735_8
  have hr := e_735_8
  linear_combination hr

theorem publicBatchWrapper86_f14352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 39) = a (.wire 72 67) * a (.virt 14563) := by
  have c45450 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45451 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45452 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_9
  simp only [← c45450, ← c45451, ← c45452] at e_735_9
  have hr := e_735_9
  linear_combination hr

theorem publicBatchWrapper86_f14353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 43) = a (.wire 72 67) * a (.virt 14564) := by
  have c45453 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45454 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45455 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_10
  simp only [← c45453, ← c45454, ← c45455] at e_735_10
  have hr := e_735_10
  linear_combination hr

theorem publicBatchWrapper86_f14354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 47) = a (.wire 72 67) * a (.virt 14565) := by
  have c45456 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45457 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45458 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_11
  simp only [← c45456, ← c45457, ← c45458] at e_735_11
  have hr := e_735_11
  linear_combination hr

theorem publicBatchWrapper86_f14355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 51) = a (.wire 72 67) * a (.virt 14566) := by
  have c45459 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45460 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45461 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_12
  simp only [← c45459, ← c45460, ← c45461] at e_735_12
  have hr := e_735_12
  linear_combination hr

theorem publicBatchWrapper86_f14356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 55) = a (.wire 72 67) * a (.virt 14567) := by
  have c45462 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45463 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45464 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_13
  simp only [← c45462, ← c45463, ← c45464] at e_735_13
  have hr := e_735_13
  linear_combination hr

theorem publicBatchWrapper86_f14357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 59) = a (.wire 72 67) * a (.virt 14568) := by
  have c45465 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45466 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45467 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_14
  simp only [← c45465, ← c45466, ← c45467] at e_735_14
  have hr := e_735_14
  linear_combination hr

theorem publicBatchWrapper86_f14358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 63) = a (.wire 72 67) * a (.virt 14569) := by
  have c45468 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45469 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45470 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_15
  simp only [← c45468, ← c45469, ← c45470] at e_735_15
  have hr := e_735_15
  linear_combination hr

theorem publicBatchWrapper86_f14359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 67) = a (.wire 75 23) * a (.virt 14610) := by
  have c45471 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45472 := (publicBatchWrapper86_copies1421 a h).1
  have c45473 := (publicBatchWrapper86_copies1421 a h).2.1
  have e_735_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_16
  simp only [← c45471, ← c45472, ← c45473] at e_735_16
  have hr := e_735_16
  linear_combination hr

theorem publicBatchWrapper86_f14360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 71) = a (.wire 75 23) * a (.virt 14611) := by
  have c45474 := (publicBatchWrapper86_copies1421 a h).2.2.1
  have c45475 := (publicBatchWrapper86_copies1421 a h).2.2.2.1
  have c45476 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.1
  have e_735_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_17
  simp only [← c45474, ← c45475, ← c45476] at e_735_17
  have hr := e_735_17
  linear_combination hr

theorem publicBatchWrapper86_f14361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 75) = a (.wire 75 23) * a (.virt 14612) := by
  have c45477 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.1
  have c45478 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.1
  have c45479 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.1
  have e_735_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_18
  simp only [← c45477, ← c45478, ← c45479] at e_735_18
  have hr := e_735_18
  linear_combination hr

theorem publicBatchWrapper86_f14362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 79) = a (.wire 75 23) * a (.virt 14613) := by
  have c45480 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.1
  have c45481 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.1
  have c45482 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_735_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_19
  simp only [← c45480, ← c45481, ← c45482] at e_735_19
  have hr := e_735_19
  linear_combination hr

theorem publicBatchWrapper86_f14363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 3) = a (.wire 75 23) * a (.virt 14614) := by
  have c45483 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45484 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45485 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_0
  simp only [← c45483, ← c45484, ← c45485] at e_736_0
  have hr := e_736_0
  linear_combination hr

theorem publicBatchWrapper86_f14364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 7) = a (.wire 75 23) * a (.virt 14615) := by
  have c45486 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45487 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45488 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_1
  simp only [← c45486, ← c45487, ← c45488] at e_736_1
  have hr := e_736_1
  linear_combination hr

theorem publicBatchWrapper86_f14365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 11) = a (.wire 75 23) * a (.virt 14616) := by
  have c45489 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45490 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45491 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_2
  simp only [← c45489, ← c45490, ← c45491] at e_736_2
  have hr := e_736_2
  linear_combination hr

theorem publicBatchWrapper86_f14366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 15) = a (.wire 75 23) * a (.virt 14617) := by
  have c45492 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45493 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45494 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_3
  simp only [← c45492, ← c45493, ← c45494] at e_736_3
  have hr := e_736_3
  linear_combination hr

theorem publicBatchWrapper86_f14367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 19) = a (.wire 75 23) * a (.virt 14618) := by
  have c45495 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45496 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45497 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_4
  simp only [← c45495, ← c45496, ← c45497] at e_736_4
  have hr := e_736_4
  linear_combination hr

theorem publicBatchWrapper86_f14368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 23) = a (.wire 75 23) * a (.virt 14619) := by
  have c45498 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45499 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45500 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_5
  simp only [← c45498, ← c45499, ← c45500] at e_736_5
  have hr := e_736_5
  linear_combination hr

theorem publicBatchWrapper86_f14369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 27) = a (.wire 75 23) * a (.virt 14620) := by
  have c45501 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45502 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45503 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_736_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_6
  simp only [← c45501, ← c45502, ← c45503] at e_736_6
  have hr := e_736_6
  linear_combination hr

theorem publicBatchWrapper86_f14370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 31) = a (.wire 75 23) * a (.virt 14621) := by
  have c45504 := (publicBatchWrapper86_copies1422 a h).1
  have c45505 := (publicBatchWrapper86_copies1422 a h).2.1
  have c45506 := (publicBatchWrapper86_copies1422 a h).2.2.1
  have e_736_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_7
  simp only [← c45504, ← c45505, ← c45506] at e_736_7
  have hr := e_736_7
  linear_combination hr

theorem publicBatchWrapper86_f14371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 35) = a (.wire 75 23) * a (.virt 14622) := by
  have c45507 := (publicBatchWrapper86_copies1422 a h).2.2.2.1
  have c45508 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.1
  have c45509 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.1
  have e_736_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_8
  simp only [← c45507, ← c45508, ← c45509] at e_736_8
  have hr := e_736_8
  linear_combination hr

theorem publicBatchWrapper86_f14372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 39) = a (.wire 75 23) * a (.virt 14623) := by
  have c45510 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.1
  have c45511 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.1
  have c45512 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.1
  have e_736_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_9
  simp only [← c45510, ← c45511, ← c45512] at e_736_9
  have hr := e_736_9
  linear_combination hr

theorem publicBatchWrapper86_f14373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 43) = a (.wire 75 23) * a (.virt 14624) := by
  have c45513 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.1
  have c45514 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45515 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_10
  simp only [← c45513, ← c45514, ← c45515] at e_736_10
  have hr := e_736_10
  linear_combination hr

theorem publicBatchWrapper86_f14374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 47) = a (.wire 75 23) * a (.virt 14625) := by
  have c45516 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45517 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45518 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_11
  simp only [← c45516, ← c45517, ← c45518] at e_736_11
  have hr := e_736_11
  linear_combination hr

theorem publicBatchWrapper86_f14375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 51) = a (.wire 75 23) * a (.virt 14626) := by
  have c45519 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45520 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45521 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_12
  simp only [← c45519, ← c45520, ← c45521] at e_736_12
  have hr := e_736_12
  linear_combination hr

theorem publicBatchWrapper86_f14376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 55) = a (.wire 75 23) * a (.virt 14627) := by
  have c45522 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45523 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45524 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_13
  simp only [← c45522, ← c45523, ← c45524] at e_736_13
  have hr := e_736_13
  linear_combination hr

theorem publicBatchWrapper86_f14377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 59) = a (.wire 75 23) * a (.virt 14628) := by
  have c45525 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45526 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45527 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_14
  simp only [← c45525, ← c45526, ← c45527] at e_736_14
  have hr := e_736_14
  linear_combination hr

theorem publicBatchWrapper86_f14378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 63) = a (.wire 75 23) * a (.virt 14629) := by
  have c45528 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45529 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45530 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_15
  simp only [← c45528, ← c45529, ← c45530] at e_736_15
  have hr := e_736_15
  linear_combination hr

theorem publicBatchWrapper86_f14379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 67) = a (.wire 75 23) * a (.virt 14630) := by
  have c45531 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45532 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45533 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_16
  simp only [← c45531, ← c45532, ← c45533] at e_736_16
  have hr := e_736_16
  linear_combination hr

theorem publicBatchWrapper86_f14380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 71) = a (.wire 75 23) * a (.virt 14631) := by
  have c45534 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45535 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45536 := (publicBatchWrapper86_copies1423 a h).1
  have e_736_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_17
  simp only [← c45534, ← c45535, ← c45536] at e_736_17
  have hr := e_736_17
  linear_combination hr

theorem publicBatchWrapper86_f14381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 75) = a (.wire 75 23) * a (.virt 14632) := by
  have c45537 := (publicBatchWrapper86_copies1423 a h).2.1
  have c45538 := (publicBatchWrapper86_copies1423 a h).2.2.1
  have c45539 := (publicBatchWrapper86_copies1423 a h).2.2.2.1
  have e_736_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_18
  simp only [← c45537, ← c45538, ← c45539] at e_736_18
  have hr := e_736_18
  linear_combination hr

theorem publicBatchWrapper86_f14382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 79) = a (.wire 75 23) * a (.virt 14633) := by
  have c45540 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.1
  have c45541 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.1
  have c45542 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.1
  have e_736_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_19
  simp only [← c45540, ← c45541, ← c45542] at e_736_19
  have hr := e_736_19
  linear_combination hr

theorem publicBatchWrapper86_f14383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 3) = a (.wire 75 23) * a (.virt 14634) := by
  have c45543 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.1
  have c45544 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.1
  have c45545 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.1
  have e_737_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_0
  simp only [← c45543, ← c45544, ← c45545] at e_737_0
  have hr := e_737_0
  linear_combination hr

theorem publicBatchWrapper86_f14384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 7) = a (.wire 75 23) * a (.virt 14635) := by
  have c45546 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45547 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45548 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_1
  simp only [← c45546, ← c45547, ← c45548] at e_737_1
  have hr := e_737_1
  linear_combination hr

theorem publicBatchWrapper86_f14385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 11) = a (.wire 75 23) * a (.virt 14636) := by
  have c45549 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45550 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45551 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_2
  simp only [← c45549, ← c45550, ← c45551] at e_737_2
  have hr := e_737_2
  linear_combination hr

theorem publicBatchWrapper86_f14386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 15) = a (.wire 75 23) * a (.virt 14637) := by
  have c45552 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45553 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45554 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_3
  simp only [← c45552, ← c45553, ← c45554] at e_737_3
  have hr := e_737_3
  linear_combination hr

theorem publicBatchWrapper86_f14387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 19) = a (.wire 75 23) * a (.virt 14638) := by
  have c45555 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45556 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45557 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_4
  simp only [← c45555, ← c45556, ← c45557] at e_737_4
  have hr := e_737_4
  linear_combination hr

theorem publicBatchWrapper86_f14388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 23) = a (.wire 75 23) * a (.virt 14639) := by
  have c45558 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45559 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45560 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_5
  simp only [← c45558, ← c45559, ← c45560] at e_737_5
  have hr := e_737_5
  linear_combination hr

theorem publicBatchWrapper86_f14389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 27) = a (.wire 75 23) * a (.virt 14640) := by
  have c45561 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45562 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45563 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_6
  simp only [← c45561, ← c45562, ← c45563] at e_737_6
  have hr := e_737_6
  linear_combination hr

theorem publicBatchWrapper86_f14390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 31) = a (.wire 75 23) * a (.virt 14641) := by
  have c45564 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45565 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45566 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_7
  simp only [← c45564, ← c45565, ← c45566] at e_737_7
  have hr := e_737_7
  linear_combination hr

theorem publicBatchWrapper86_f14391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 35) = a (.wire 75 23) * a (.virt 14642) := by
  have c45567 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45568 := (publicBatchWrapper86_copies1424 a h).1
  have c45569 := (publicBatchWrapper86_copies1424 a h).2.1
  have e_737_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_8
  simp only [← c45567, ← c45568, ← c45569] at e_737_8
  have hr := e_737_8
  linear_combination hr

theorem publicBatchWrapper86_f14392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 39) = a (.wire 75 23) * a (.virt 14643) := by
  have c45570 := (publicBatchWrapper86_copies1424 a h).2.2.1
  have c45571 := (publicBatchWrapper86_copies1424 a h).2.2.2.1
  have c45572 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.1
  have e_737_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_9
  simp only [← c45570, ← c45571, ← c45572] at e_737_9
  have hr := e_737_9
  linear_combination hr

theorem publicBatchWrapper86_f14393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 43) = a (.wire 75 23) * a (.virt 14644) := by
  have c45573 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.1
  have c45574 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.1
  have c45575 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.1
  have e_737_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_10
  simp only [← c45573, ← c45574, ← c45575] at e_737_10
  have hr := e_737_10
  linear_combination hr

theorem publicBatchWrapper86_f14394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 47) = a (.wire 75 23) * a (.virt 14645) := by
  have c45576 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.1
  have c45577 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.1
  have c45578 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_737_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_11
  simp only [← c45576, ← c45577, ← c45578] at e_737_11
  have hr := e_737_11
  linear_combination hr

theorem publicBatchWrapper86_f14395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 51) = a (.wire 75 23) * a (.virt 14646) := by
  have c45579 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45580 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45581 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_12
  simp only [← c45579, ← c45580, ← c45581] at e_737_12
  have hr := e_737_12
  linear_combination hr

theorem publicBatchWrapper86_f14396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 55) = a (.wire 75 23) * a (.virt 14647) := by
  have c45582 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45583 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45584 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_13
  simp only [← c45582, ← c45583, ← c45584] at e_737_13
  have hr := e_737_13
  linear_combination hr

theorem publicBatchWrapper86_f14397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 59) = a (.wire 75 23) * a (.virt 14648) := by
  have c45585 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45586 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45587 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_14
  simp only [← c45585, ← c45586, ← c45587] at e_737_14
  have hr := e_737_14
  linear_combination hr

theorem publicBatchWrapper86_f14398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 63) = a (.wire 75 23) * a (.virt 14649) := by
  have c45588 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45589 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45590 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_15
  simp only [← c45588, ← c45589, ← c45590] at e_737_15
  have hr := e_737_15
  linear_combination hr

theorem publicBatchWrapper86_f14399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 67) = a (.wire 75 23) * a (.virt 14650) := by
  have c45591 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45592 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45593 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_16
  simp only [← c45591, ← c45592, ← c45593] at e_737_16
  have hr := e_737_16
  linear_combination hr

theorem publicBatchWrapper86_f14400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 71) = a (.wire 75 23) * a (.virt 14651) := by
  have c45594 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45595 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45596 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_17
  simp only [← c45594, ← c45595, ← c45596] at e_737_17
  have hr := e_737_17
  linear_combination hr

theorem publicBatchWrapper86_f14401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 75) = a (.wire 75 23) * a (.virt 14652) := by
  have c45597 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45598 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45599 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_737_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_18
  simp only [← c45597, ← c45598, ← c45599] at e_737_18
  have hr := e_737_18
  linear_combination hr

theorem publicBatchWrapper86_f14402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 79) = a (.wire 75 23) * a (.virt 14653) := by
  have c45600 := (publicBatchWrapper86_copies1425 a h).1
  have c45601 := (publicBatchWrapper86_copies1425 a h).2.1
  have c45602 := (publicBatchWrapper86_copies1425 a h).2.2.1
  have e_737_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_19
  simp only [← c45600, ← c45601, ← c45602] at e_737_19
  have hr := e_737_19
  linear_combination hr

theorem publicBatchWrapper86_f14403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 3) = a (.wire 75 23) * a (.virt 14654) := by
  have c45603 := (publicBatchWrapper86_copies1425 a h).2.2.2.1
  have c45604 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.1
  have c45605 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.1
  have e_738_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_0
  simp only [← c45603, ← c45604, ← c45605] at e_738_0
  have hr := e_738_0
  linear_combination hr

theorem publicBatchWrapper86_f14404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 7) = a (.wire 75 23) * a (.virt 14655) := by
  have c45606 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.1
  have c45607 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.1
  have c45608 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.1
  have e_738_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_1
  simp only [← c45606, ← c45607, ← c45608] at e_738_1
  have hr := e_738_1
  linear_combination hr

theorem publicBatchWrapper86_f14405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 11) = a (.wire 75 23) * a (.virt 14656) := by
  have c45609 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.1
  have c45610 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45611 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_2
  simp only [← c45609, ← c45610, ← c45611] at e_738_2
  have hr := e_738_2
  linear_combination hr

theorem publicBatchWrapper86_f14406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 15) = a (.wire 75 23) * a (.virt 14657) := by
  have c45612 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45613 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45614 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_3
  simp only [← c45612, ← c45613, ← c45614] at e_738_3
  have hr := e_738_3
  linear_combination hr

theorem publicBatchWrapper86_f14407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 19) = a (.wire 75 23) * a (.virt 14658) := by
  have c45615 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45616 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45617 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_4
  simp only [← c45615, ← c45616, ← c45617] at e_738_4
  have hr := e_738_4
  linear_combination hr

theorem publicBatchWrapper86_f14408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 23) = a (.wire 75 23) * a (.virt 14659) := by
  have c45618 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45619 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45620 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_5
  simp only [← c45618, ← c45619, ← c45620] at e_738_5
  have hr := e_738_5
  linear_combination hr

theorem publicBatchWrapper86_f14409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 27) = a (.wire 75 23) * a (.virt 14660) := by
  have c45621 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45622 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45623 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_6
  simp only [← c45621, ← c45622, ← c45623] at e_738_6
  have hr := e_738_6
  linear_combination hr

theorem publicBatchWrapper86_f14410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 31) = a (.wire 75 23) * a (.virt 14661) := by
  have c45624 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45625 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45626 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_7
  simp only [← c45624, ← c45625, ← c45626] at e_738_7
  have hr := e_738_7
  linear_combination hr

theorem publicBatchWrapper86_f14411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 35) = a (.wire 75 23) * a (.virt 14662) := by
  have c45627 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45628 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45629 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_8
  simp only [← c45627, ← c45628, ← c45629] at e_738_8
  have hr := e_738_8
  linear_combination hr

theorem publicBatchWrapper86_f14412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 39) = a (.wire 75 23) * a (.virt 14663) := by
  have c45630 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45631 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45632 := (publicBatchWrapper86_copies1426 a h).1
  have e_738_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_9
  simp only [← c45630, ← c45631, ← c45632] at e_738_9
  have hr := e_738_9
  linear_combination hr

theorem publicBatchWrapper86_f14413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 43) = a (.wire 75 23) * a (.virt 14664) := by
  have c45633 := (publicBatchWrapper86_copies1426 a h).2.1
  have c45634 := (publicBatchWrapper86_copies1426 a h).2.2.1
  have c45635 := (publicBatchWrapper86_copies1426 a h).2.2.2.1
  have e_738_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_10
  simp only [← c45633, ← c45634, ← c45635] at e_738_10
  have hr := e_738_10
  linear_combination hr

theorem publicBatchWrapper86_f14414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 47) = a (.wire 75 23) * a (.virt 14665) := by
  have c45636 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.1
  have c45637 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.1
  have c45638 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.1
  have e_738_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_11
  simp only [← c45636, ← c45637, ← c45638] at e_738_11
  have hr := e_738_11
  linear_combination hr

theorem publicBatchWrapper86_f14415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 51) = a (.wire 75 23) * a (.virt 14666) := by
  have c45639 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.1
  have c45640 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.1
  have c45641 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.1
  have e_738_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_12
  simp only [← c45639, ← c45640, ← c45641] at e_738_12
  have hr := e_738_12
  linear_combination hr

theorem publicBatchWrapper86_f14416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 55) = a (.wire 75 23) * a (.virt 14667) := by
  have c45642 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45643 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45644 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_13
  simp only [← c45642, ← c45643, ← c45644] at e_738_13
  have hr := e_738_13
  linear_combination hr

theorem publicBatchWrapper86_f14417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 59) = a (.wire 75 23) * a (.virt 14668) := by
  have c45645 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45646 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45647 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_14
  simp only [← c45645, ← c45646, ← c45647] at e_738_14
  have hr := e_738_14
  linear_combination hr

theorem publicBatchWrapper86_f14418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 63) = a (.wire 75 23) * a (.virt 14669) := by
  have c45648 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45649 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45650 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_15
  simp only [← c45648, ← c45649, ← c45650] at e_738_15
  have hr := e_738_15
  linear_combination hr

theorem publicBatchWrapper86_f14419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 67) = a (.wire 75 23) * a (.virt 14670) := by
  have c45651 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45652 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45653 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_16
  simp only [← c45651, ← c45652, ← c45653] at e_738_16
  have hr := e_738_16
  linear_combination hr

theorem publicBatchWrapper86_f14420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 71) = a (.wire 75 23) * a (.virt 14671) := by
  have c45654 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45655 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45656 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_17
  simp only [← c45654, ← c45655, ← c45656] at e_738_17
  have hr := e_738_17
  linear_combination hr

theorem publicBatchWrapper86_f14421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 75) = a (.wire 75 23) * a (.virt 14672) := by
  have c45657 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45658 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45659 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_18
  simp only [← c45657, ← c45658, ← c45659] at e_738_18
  have hr := e_738_18
  linear_combination hr

theorem publicBatchWrapper86_f14422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 79) = a (.wire 75 23) * a (.virt 14673) := by
  have c45660 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45661 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45662 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_19
  simp only [← c45660, ← c45661, ← c45662] at e_738_19
  have hr := e_738_19
  linear_combination hr

theorem publicBatchWrapper86_f14423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 3) = a (.wire 75 23) * a (.virt 14674) := by
  have c45663 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45664 := (publicBatchWrapper86_copies1427 a h).1
  have c45665 := (publicBatchWrapper86_copies1427 a h).2.1
  have e_739_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_0
  simp only [← c45663, ← c45664, ← c45665] at e_739_0
  have hr := e_739_0
  linear_combination hr

theorem publicBatchWrapper86_f14424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 7) = a (.wire 75 23) * a (.virt 14675) := by
  have c45666 := (publicBatchWrapper86_copies1427 a h).2.2.1
  have c45667 := (publicBatchWrapper86_copies1427 a h).2.2.2.1
  have c45668 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.1
  have e_739_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_1
  simp only [← c45666, ← c45667, ← c45668] at e_739_1
  have hr := e_739_1
  linear_combination hr

theorem publicBatchWrapper86_f14425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 11) = a (.wire 75 23) * a (.virt 14676) := by
  have c45669 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.1
  have c45670 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.1
  have c45671 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.1
  have e_739_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_2
  simp only [← c45669, ← c45670, ← c45671] at e_739_2
  have hr := e_739_2
  linear_combination hr

theorem publicBatchWrapper86_f14426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 15) = a (.wire 75 23) * a (.virt 14677) := by
  have c45672 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.1
  have c45673 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.1
  have c45674 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_739_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_3
  simp only [← c45672, ← c45673, ← c45674] at e_739_3
  have hr := e_739_3
  linear_combination hr

theorem publicBatchWrapper86_f14427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 19) = a (.wire 75 23) * a (.virt 14678) := by
  have c45675 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45676 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45677 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_4
  simp only [← c45675, ← c45676, ← c45677] at e_739_4
  have hr := e_739_4
  linear_combination hr

theorem publicBatchWrapper86_f14428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 23) = a (.wire 75 23) * a (.virt 14679) := by
  have c45678 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45679 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45680 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_5
  simp only [← c45678, ← c45679, ← c45680] at e_739_5
  have hr := e_739_5
  linear_combination hr

theorem publicBatchWrapper86_f14429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 27) = a (.wire 75 23) * a (.virt 14680) := by
  have c45681 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45682 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45683 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_6
  simp only [← c45681, ← c45682, ← c45683] at e_739_6
  have hr := e_739_6
  linear_combination hr

theorem publicBatchWrapper86_f14430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 31) = a (.wire 75 23) * a (.virt 14681) := by
  have c45684 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45685 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45686 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_7
  simp only [← c45684, ← c45685, ← c45686] at e_739_7
  have hr := e_739_7
  linear_combination hr

theorem publicBatchWrapper86_f14431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 35) = a (.wire 75 23) * a (.virt 14682) := by
  have c45687 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45688 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45689 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_8
  simp only [← c45687, ← c45688, ← c45689] at e_739_8
  have hr := e_739_8
  linear_combination hr

theorem publicBatchWrapper86_f14432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 39) = a (.wire 75 23) * a (.virt 14683) := by
  have c45690 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45691 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45692 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_9
  simp only [← c45690, ← c45691, ← c45692] at e_739_9
  have hr := e_739_9
  linear_combination hr

theorem publicBatchWrapper86_f14433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 43) = a (.wire 75 23) * a (.virt 14684) := by
  have c45693 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45694 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45695 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_739_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_10
  simp only [← c45693, ← c45694, ← c45695] at e_739_10
  have hr := e_739_10
  linear_combination hr

theorem publicBatchWrapper86_f14434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 47) = a (.wire 75 23) * a (.virt 14685) := by
  have c45696 := (publicBatchWrapper86_copies1428 a h).1
  have c45697 := (publicBatchWrapper86_copies1428 a h).2.1
  have c45698 := (publicBatchWrapper86_copies1428 a h).2.2.1
  have e_739_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_11
  simp only [← c45696, ← c45697, ← c45698] at e_739_11
  have hr := e_739_11
  linear_combination hr

theorem publicBatchWrapper86_f14435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 51) = a (.wire 75 23) * a (.virt 14686) := by
  have c45699 := (publicBatchWrapper86_copies1428 a h).2.2.2.1
  have c45700 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.1
  have c45701 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.1
  have e_739_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_12
  simp only [← c45699, ← c45700, ← c45701] at e_739_12
  have hr := e_739_12
  linear_combination hr

theorem publicBatchWrapper86_f14436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 55) = a (.wire 75 23) * a (.virt 14687) := by
  have c45702 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.1
  have c45703 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.1
  have c45704 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.1
  have e_739_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_13
  simp only [← c45702, ← c45703, ← c45704] at e_739_13
  have hr := e_739_13
  linear_combination hr

theorem publicBatchWrapper86_f14437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 59) = a (.wire 75 23) * a (.virt 14688) := by
  have c45705 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.1
  have c45706 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45707 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_14
  simp only [← c45705, ← c45706, ← c45707] at e_739_14
  have hr := e_739_14
  linear_combination hr

theorem publicBatchWrapper86_f14438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 63) = a (.wire 75 23) * a (.virt 14689) := by
  have c45708 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45709 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45710 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_15
  simp only [← c45708, ← c45709, ← c45710] at e_739_15
  have hr := e_739_15
  linear_combination hr

theorem publicBatchWrapper86_f14439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 67) = a (.wire 75 23) * a (.virt 14690) := by
  have c45711 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45712 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45713 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_16
  simp only [← c45711, ← c45712, ← c45713] at e_739_16
  have hr := e_739_16
  linear_combination hr

theorem publicBatchWrapper86_f14440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 71) = a (.wire 75 23) * a (.virt 14691) := by
  have c45714 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45715 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45716 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_17
  simp only [← c45714, ← c45715, ← c45716] at e_739_17
  have hr := e_739_17
  linear_combination hr

theorem publicBatchWrapper86_f14441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 75) = a (.wire 75 23) * a (.virt 14692) := by
  have c45717 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45718 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45719 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_18
  simp only [← c45717, ← c45718, ← c45719] at e_739_18
  have hr := e_739_18
  linear_combination hr

theorem publicBatchWrapper86_f14442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 79) = a (.wire 75 23) * a (.virt 14693) := by
  have c45720 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45721 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45722 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_19
  simp only [← c45720, ← c45721, ← c45722] at e_739_19
  have hr := e_739_19
  linear_combination hr

theorem publicBatchWrapper86_f14443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 3) = a (.wire 75 23) * a (.virt 14694) := by
  have c45723 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45724 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45725 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_0
  simp only [← c45723, ← c45724, ← c45725] at e_740_0
  have hr := e_740_0
  linear_combination hr

theorem publicBatchWrapper86_f14444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 7) = a (.wire 75 23) * a (.virt 14695) := by
  have c45726 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45727 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45728 := (publicBatchWrapper86_copies1429 a h).1
  have e_740_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_1
  simp only [← c45726, ← c45727, ← c45728] at e_740_1
  have hr := e_740_1
  linear_combination hr

theorem publicBatchWrapper86_f14445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 11) = a (.wire 75 23) * a (.virt 14696) := by
  have c45729 := (publicBatchWrapper86_copies1429 a h).2.1
  have c45730 := (publicBatchWrapper86_copies1429 a h).2.2.1
  have c45731 := (publicBatchWrapper86_copies1429 a h).2.2.2.1
  have e_740_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_2
  simp only [← c45729, ← c45730, ← c45731] at e_740_2
  have hr := e_740_2
  linear_combination hr

theorem publicBatchWrapper86_f14446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 15) = a (.wire 75 23) * a (.virt 14697) := by
  have c45732 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.1
  have c45733 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.1
  have c45734 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.1
  have e_740_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_3
  simp only [← c45732, ← c45733, ← c45734] at e_740_3
  have hr := e_740_3
  linear_combination hr

theorem publicBatchWrapper86_f14447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 19) = a (.wire 75 23) * a (.virt 14698) := by
  have c45735 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.1
  have c45736 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.1
  have c45737 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.1
  have e_740_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_4
  simp only [← c45735, ← c45736, ← c45737] at e_740_4
  have hr := e_740_4
  linear_combination hr

theorem publicBatchWrapper86_f14448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 23) = a (.wire 75 23) * a (.virt 14699) := by
  have c45738 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45739 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45740 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_5
  simp only [← c45738, ← c45739, ← c45740] at e_740_5
  have hr := e_740_5
  linear_combination hr

theorem publicBatchWrapper86_f14449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 27) = a (.wire 75 23) * a (.virt 14700) := by
  have c45741 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45742 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45743 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_6
  simp only [← c45741, ← c45742, ← c45743] at e_740_6
  have hr := e_740_6
  linear_combination hr

theorem publicBatchWrapper86_f14450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 31) = a (.wire 75 23) * a (.virt 14701) := by
  have c45744 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45745 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45746 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_7
  simp only [← c45744, ← c45745, ← c45746] at e_740_7
  have hr := e_740_7
  linear_combination hr

theorem publicBatchWrapper86_f14451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 35) = a (.wire 75 23) * a (.virt 14702) := by
  have c45747 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45748 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45749 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_8
  simp only [← c45747, ← c45748, ← c45749] at e_740_8
  have hr := e_740_8
  linear_combination hr

theorem publicBatchWrapper86_f14452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 39) = a (.wire 75 23) * a (.virt 14703) := by
  have c45750 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45751 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45752 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_9
  simp only [← c45750, ← c45751, ← c45752] at e_740_9
  have hr := e_740_9
  linear_combination hr

theorem publicBatchWrapper86_f14453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 43) = a (.wire 75 23) * a (.virt 14704) := by
  have c45753 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45754 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45755 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_10
  simp only [← c45753, ← c45754, ← c45755] at e_740_10
  have hr := e_740_10
  linear_combination hr

theorem publicBatchWrapper86_f14454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 47) = a (.wire 75 23) * a (.virt 14705) := by
  have c45756 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45757 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45758 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_11
  simp only [← c45756, ← c45757, ← c45758] at e_740_11
  have hr := e_740_11
  linear_combination hr

theorem publicBatchWrapper86_f14455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 51) = a (.wire 75 23) * a (.virt 14706) := by
  have c45759 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45760 := (publicBatchWrapper86_copies1430 a h).1
  have c45761 := (publicBatchWrapper86_copies1430 a h).2.1
  have e_740_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_12
  simp only [← c45759, ← c45760, ← c45761] at e_740_12
  have hr := e_740_12
  linear_combination hr

theorem publicBatchWrapper86_f14456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 55) = a (.wire 75 23) * a (.virt 14707) := by
  have c45762 := (publicBatchWrapper86_copies1430 a h).2.2.1
  have c45763 := (publicBatchWrapper86_copies1430 a h).2.2.2.1
  have c45764 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.1
  have e_740_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_13
  simp only [← c45762, ← c45763, ← c45764] at e_740_13
  have hr := e_740_13
  linear_combination hr

theorem publicBatchWrapper86_f14457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 59) = a (.wire 75 23) * a (.virt 14708) := by
  have c45765 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.1
  have c45766 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.1
  have c45767 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.1
  have e_740_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_14
  simp only [← c45765, ← c45766, ← c45767] at e_740_14
  have hr := e_740_14
  linear_combination hr

theorem publicBatchWrapper86_f14458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 63) = a (.wire 75 23) * a (.virt 14709) := by
  have c45768 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.1
  have c45769 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.1
  have c45770 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_740_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_15
  simp only [← c45768, ← c45769, ← c45770] at e_740_15
  have hr := e_740_15
  linear_combination hr

theorem publicBatchWrapper86_f14459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 67) = a (.wire 75 23) * a (.virt 14710) := by
  have c45771 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45772 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45773 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_16
  simp only [← c45771, ← c45772, ← c45773] at e_740_16
  have hr := e_740_16
  linear_combination hr

theorem publicBatchWrapper86_f14460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 71) = a (.wire 75 23) * a (.virt 14711) := by
  have c45774 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45775 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45776 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_17
  simp only [← c45774, ← c45775, ← c45776] at e_740_17
  have hr := e_740_17
  linear_combination hr

theorem publicBatchWrapper86_f14461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 75) = a (.wire 75 23) * a (.virt 14712) := by
  have c45777 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45778 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45779 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_18
  simp only [← c45777, ← c45778, ← c45779] at e_740_18
  have hr := e_740_18
  linear_combination hr

theorem publicBatchWrapper86_f14462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 79) = a (.wire 75 23) * a (.virt 14713) := by
  have c45780 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45781 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45782 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_19
  simp only [← c45780, ← c45781, ← c45782] at e_740_19
  have hr := e_740_19
  linear_combination hr

theorem publicBatchWrapper86_f14463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 3) = a (.wire 75 23) * a (.virt 14714) := by
  have c45783 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45784 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45785 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_0
  simp only [← c45783, ← c45784, ← c45785] at e_741_0
  have hr := e_741_0
  linear_combination hr

theorem publicBatchWrapper86_f14464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 7) = a (.wire 75 23) * a (.virt 14715) := by
  have c45786 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45787 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45788 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_1
  simp only [← c45786, ← c45787, ← c45788] at e_741_1
  have hr := e_741_1
  linear_combination hr

theorem publicBatchWrapper86_f14465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 11) = a (.wire 75 23) * a (.virt 14716) := by
  have c45789 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45790 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45791 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_741_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_2
  simp only [← c45789, ← c45790, ← c45791] at e_741_2
  have hr := e_741_2
  linear_combination hr

theorem publicBatchWrapper86_f14466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 15) = a (.wire 75 23) * a (.virt 14717) := by
  have c45792 := (publicBatchWrapper86_copies1431 a h).1
  have c45793 := (publicBatchWrapper86_copies1431 a h).2.1
  have c45794 := (publicBatchWrapper86_copies1431 a h).2.2.1
  have e_741_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_3
  simp only [← c45792, ← c45793, ← c45794] at e_741_3
  have hr := e_741_3
  linear_combination hr

theorem publicBatchWrapper86_f14467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 19) = a (.wire 75 23) * a (.virt 14718) := by
  have c45795 := (publicBatchWrapper86_copies1431 a h).2.2.2.1
  have c45796 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.1
  have c45797 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.1
  have e_741_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_4
  simp only [← c45795, ← c45796, ← c45797] at e_741_4
  have hr := e_741_4
  linear_combination hr

theorem publicBatchWrapper86_f14468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 23) = a (.wire 75 23) * a (.virt 14719) := by
  have c45798 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.1
  have c45799 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.1
  have c45800 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.1
  have e_741_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_5
  simp only [← c45798, ← c45799, ← c45800] at e_741_5
  have hr := e_741_5
  linear_combination hr

theorem publicBatchWrapper86_f14469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 27) = a (.wire 75 23) * a (.virt 14720) := by
  have c45801 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.1
  have c45802 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45803 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_6
  simp only [← c45801, ← c45802, ← c45803] at e_741_6
  have hr := e_741_6
  linear_combination hr

theorem publicBatchWrapper86_f14470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 31) = a (.wire 75 23) * a (.virt 14721) := by
  have c45804 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45805 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45806 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_7
  simp only [← c45804, ← c45805, ← c45806] at e_741_7
  have hr := e_741_7
  linear_combination hr

theorem publicBatchWrapper86_f14471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 35) = a (.wire 75 23) * a (.virt 14722) := by
  have c45807 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45808 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45809 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_8
  simp only [← c45807, ← c45808, ← c45809] at e_741_8
  have hr := e_741_8
  linear_combination hr

theorem publicBatchWrapper86_f14472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 39) = a (.wire 75 23) * a (.virt 14723) := by
  have c45810 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45811 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45812 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_9
  simp only [← c45810, ← c45811, ← c45812] at e_741_9
  have hr := e_741_9
  linear_combination hr

theorem publicBatchWrapper86_f14473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 43) = a (.wire 75 23) * a (.virt 14724) := by
  have c45813 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45814 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45815 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_10
  simp only [← c45813, ← c45814, ← c45815] at e_741_10
  have hr := e_741_10
  linear_combination hr

theorem publicBatchWrapper86_f14474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 47) = a (.wire 75 23) * a (.virt 14725) := by
  have c45816 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45817 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45818 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_11
  simp only [← c45816, ← c45817, ← c45818] at e_741_11
  have hr := e_741_11
  linear_combination hr

theorem publicBatchWrapper86_f14475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 51) = a (.wire 75 23) * a (.virt 14726) := by
  have c45819 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45820 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45821 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_12
  simp only [← c45819, ← c45820, ← c45821] at e_741_12
  have hr := e_741_12
  linear_combination hr

theorem publicBatchWrapper86_f14476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 55) = a (.wire 75 23) * a (.virt 14727) := by
  have c45822 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45823 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45824 := (publicBatchWrapper86_copies1432 a h).1
  have e_741_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_13
  simp only [← c45822, ← c45823, ← c45824] at e_741_13
  have hr := e_741_13
  linear_combination hr

theorem publicBatchWrapper86_f14477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 59) = a (.wire 75 23) * a (.virt 14728) := by
  have c45825 := (publicBatchWrapper86_copies1432 a h).2.1
  have c45826 := (publicBatchWrapper86_copies1432 a h).2.2.1
  have c45827 := (publicBatchWrapper86_copies1432 a h).2.2.2.1
  have e_741_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_14
  simp only [← c45825, ← c45826, ← c45827] at e_741_14
  have hr := e_741_14
  linear_combination hr

theorem publicBatchWrapper86_f14478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 63) = a (.wire 75 23) * a (.virt 14729) := by
  have c45828 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.1
  have c45829 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.1
  have c45830 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.1
  have e_741_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_15
  simp only [← c45828, ← c45829, ← c45830] at e_741_15
  have hr := e_741_15
  linear_combination hr

theorem publicBatchWrapper86_f14479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 67) = a (.wire 75 23) * a (.virt 14730) := by
  have c45831 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.1
  have c45832 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.1
  have c45833 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.1
  have e_741_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_16
  simp only [← c45831, ← c45832, ← c45833] at e_741_16
  have hr := e_741_16
  linear_combination hr

theorem publicBatchWrapper86_f14480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 71) = a (.wire 75 23) * a (.virt 14731) := by
  have c45834 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45835 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45836 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_17
  simp only [← c45834, ← c45835, ← c45836] at e_741_17
  have hr := e_741_17
  linear_combination hr

theorem publicBatchWrapper86_f14481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 75) = a (.wire 75 23) * a (.virt 14732) := by
  have c45837 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45838 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45839 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_18
  simp only [← c45837, ← c45838, ← c45839] at e_741_18
  have hr := e_741_18
  linear_combination hr

theorem publicBatchWrapper86_f14482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 79) = a (.wire 75 23) * a (.virt 14733) := by
  have c45840 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45841 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45842 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_19
  simp only [← c45840, ← c45841, ← c45842] at e_741_19
  have hr := e_741_19
  linear_combination hr

theorem publicBatchWrapper86_f14483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 3) = a (.wire 75 23) * a (.virt 14734) := by
  have c45843 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45844 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45845 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_0
  simp only [← c45843, ← c45844, ← c45845] at e_742_0
  have hr := e_742_0
  linear_combination hr

theorem publicBatchWrapper86_f14484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 7) = a (.wire 75 23) * a (.virt 14735) := by
  have c45846 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45847 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45848 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_1
  simp only [← c45846, ← c45847, ← c45848] at e_742_1
  have hr := e_742_1
  linear_combination hr

theorem publicBatchWrapper86_f14485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 11) = a (.wire 75 23) * a (.virt 14736) := by
  have c45849 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45850 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45851 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_2
  simp only [← c45849, ← c45850, ← c45851] at e_742_2
  have hr := e_742_2
  linear_combination hr

theorem publicBatchWrapper86_f14486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 15) = a (.wire 75 23) * a (.virt 14737) := by
  have c45852 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45853 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45854 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_3
  simp only [← c45852, ← c45853, ← c45854] at e_742_3
  have hr := e_742_3
  linear_combination hr

theorem publicBatchWrapper86_f14487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 19) = a (.wire 75 23) * a (.virt 14738) := by
  have c45855 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45856 := (publicBatchWrapper86_copies1433 a h).1
  have c45857 := (publicBatchWrapper86_copies1433 a h).2.1
  have e_742_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_4
  simp only [← c45855, ← c45856, ← c45857] at e_742_4
  have hr := e_742_4
  linear_combination hr

theorem publicBatchWrapper86_f14488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 23) = a (.wire 75 23) * a (.virt 14739) := by
  have c45858 := (publicBatchWrapper86_copies1433 a h).2.2.1
  have c45859 := (publicBatchWrapper86_copies1433 a h).2.2.2.1
  have c45860 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.1
  have e_742_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_5
  simp only [← c45858, ← c45859, ← c45860] at e_742_5
  have hr := e_742_5
  linear_combination hr

theorem publicBatchWrapper86_f14489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 27) = a (.wire 75 23) * a (.virt 14740) := by
  have c45861 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.1
  have c45862 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.1
  have c45863 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.1
  have e_742_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_6
  simp only [← c45861, ← c45862, ← c45863] at e_742_6
  have hr := e_742_6
  linear_combination hr

theorem publicBatchWrapper86_f14490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 31) = a (.wire 75 23) * a (.virt 14741) := by
  have c45864 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.1
  have c45865 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.1
  have c45866 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_742_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_7
  simp only [← c45864, ← c45865, ← c45866] at e_742_7
  have hr := e_742_7
  linear_combination hr

theorem publicBatchWrapper86_f14491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 35) = a (.wire 75 23) * a (.virt 14742) := by
  have c45867 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45868 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45869 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_8
  simp only [← c45867, ← c45868, ← c45869] at e_742_8
  have hr := e_742_8
  linear_combination hr

theorem publicBatchWrapper86_f14492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 39) = a (.wire 75 23) * a (.virt 14743) := by
  have c45870 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45871 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45872 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_9
  simp only [← c45870, ← c45871, ← c45872] at e_742_9
  have hr := e_742_9
  linear_combination hr

theorem publicBatchWrapper86_f14493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 43) = a (.wire 75 23) * a (.virt 14744) := by
  have c45873 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45874 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45875 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_10
  simp only [← c45873, ← c45874, ← c45875] at e_742_10
  have hr := e_742_10
  linear_combination hr

theorem publicBatchWrapper86_f14494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 47) = a (.wire 75 23) * a (.virt 14745) := by
  have c45876 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45877 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45878 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_11
  simp only [← c45876, ← c45877, ← c45878] at e_742_11
  have hr := e_742_11
  linear_combination hr

theorem publicBatchWrapper86_f14495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 51) = a (.wire 75 23) * a (.virt 14746) := by
  have c45879 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45880 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45881 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_12
  simp only [← c45879, ← c45880, ← c45881] at e_742_12
  have hr := e_742_12
  linear_combination hr

theorem publicBatchWrapper86_f14496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 55) = a (.wire 75 23) * a (.virt 14747) := by
  have c45882 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45883 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45884 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_13
  simp only [← c45882, ← c45883, ← c45884] at e_742_13
  have hr := e_742_13
  linear_combination hr

theorem publicBatchWrapper86_f14497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 59) = a (.wire 75 23) * a (.virt 14748) := by
  have c45885 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45886 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45887 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_742_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_14
  simp only [← c45885, ← c45886, ← c45887] at e_742_14
  have hr := e_742_14
  linear_combination hr

theorem publicBatchWrapper86_f14498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 63) = a (.wire 75 23) * a (.virt 14749) := by
  have c45888 := (publicBatchWrapper86_copies1434 a h).1
  have c45889 := (publicBatchWrapper86_copies1434 a h).2.1
  have c45890 := (publicBatchWrapper86_copies1434 a h).2.2.1
  have e_742_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_15
  simp only [← c45888, ← c45889, ← c45890] at e_742_15
  have hr := e_742_15
  linear_combination hr

theorem publicBatchWrapper86_f14499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 67) = a (.wire 75 23) * a (.virt 14750) := by
  have c45891 := (publicBatchWrapper86_copies1434 a h).2.2.2.1
  have c45892 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.1
  have c45893 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.1
  have e_742_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_16
  simp only [← c45891, ← c45892, ← c45893] at e_742_16
  have hr := e_742_16
  linear_combination hr

theorem publicBatchWrapper86_f14500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 71) = a (.wire 75 23) * a (.virt 14751) := by
  have c45894 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.1
  have c45895 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.1
  have c45896 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.1
  have e_742_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_17
  simp only [← c45894, ← c45895, ← c45896] at e_742_17
  have hr := e_742_17
  linear_combination hr

theorem publicBatchWrapper86_f14501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 75) = a (.wire 75 23) * a (.virt 14752) := by
  have c45897 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.1
  have c45898 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45899 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_18
  simp only [← c45897, ← c45898, ← c45899] at e_742_18
  have hr := e_742_18
  linear_combination hr

theorem publicBatchWrapper86_f14502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 79) = a (.wire 75 23) * a (.virt 14753) := by
  have c45900 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45901 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45902 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_19
  simp only [← c45900, ← c45901, ← c45902] at e_742_19
  have hr := e_742_19
  linear_combination hr

theorem publicBatchWrapper86_f14503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 3) = a (.wire 75 23) * a (.virt 14754) := by
  have c45903 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45904 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45905 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_0
  simp only [← c45903, ← c45904, ← c45905] at e_743_0
  have hr := e_743_0
  linear_combination hr

theorem publicBatchWrapper86_f14504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 7) = a (.wire 75 23) * a (.virt 14755) := by
  have c45906 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45907 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45908 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_1
  simp only [← c45906, ← c45907, ← c45908] at e_743_1
  have hr := e_743_1
  linear_combination hr

theorem publicBatchWrapper86_f14505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 11) = a (.wire 75 23) * a (.virt 14756) := by
  have c45909 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45910 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45911 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_2
  simp only [← c45909, ← c45910, ← c45911] at e_743_2
  have hr := e_743_2
  linear_combination hr

theorem publicBatchWrapper86_f14506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 15) = a (.wire 75 23) * a (.virt 14757) := by
  have c45912 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45913 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45914 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_3
  simp only [← c45912, ← c45913, ← c45914] at e_743_3
  have hr := e_743_3
  linear_combination hr

theorem publicBatchWrapper86_f14507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 19) = a (.wire 75 23) * a (.virt 14758) := by
  have c45915 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45916 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45917 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_4
  simp only [← c45915, ← c45916, ← c45917] at e_743_4
  have hr := e_743_4
  linear_combination hr

theorem publicBatchWrapper86_f14508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 23) = a (.wire 75 23) * a (.virt 14759) := by
  have c45918 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45919 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45920 := (publicBatchWrapper86_copies1435 a h).1
  have e_743_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_5
  simp only [← c45918, ← c45919, ← c45920] at e_743_5
  have hr := e_743_5
  linear_combination hr

theorem publicBatchWrapper86_f14509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 27) = a (.wire 75 23) * a (.virt 14760) := by
  have c45921 := (publicBatchWrapper86_copies1435 a h).2.1
  have c45922 := (publicBatchWrapper86_copies1435 a h).2.2.1
  have c45923 := (publicBatchWrapper86_copies1435 a h).2.2.2.1
  have e_743_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_6
  simp only [← c45921, ← c45922, ← c45923] at e_743_6
  have hr := e_743_6
  linear_combination hr

theorem publicBatchWrapper86_f14510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 31) = a (.wire 75 23) * a (.virt 14761) := by
  have c45924 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.1
  have c45925 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.1
  have c45926 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.1
  have e_743_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_7
  simp only [← c45924, ← c45925, ← c45926] at e_743_7
  have hr := e_743_7
  linear_combination hr

theorem publicBatchWrapper86_f14511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 35) = a (.wire 75 23) * a (.virt 14762) := by
  have c45927 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.1
  have c45928 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.1
  have c45929 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.1
  have e_743_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_8
  simp only [← c45927, ← c45928, ← c45929] at e_743_8
  have hr := e_743_8
  linear_combination hr

theorem publicBatchWrapper86_f14512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 39) = a (.wire 75 23) * a (.virt 14763) := by
  have c45930 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45931 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45932 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_9
  simp only [← c45930, ← c45931, ← c45932] at e_743_9
  have hr := e_743_9
  linear_combination hr

theorem publicBatchWrapper86_f14513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 43) = a (.wire 75 23) * a (.virt 14764) := by
  have c45933 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45934 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45935 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_10
  simp only [← c45933, ← c45934, ← c45935] at e_743_10
  have hr := e_743_10
  linear_combination hr

theorem publicBatchWrapper86_f14514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 47) = a (.wire 75 23) * a (.virt 14765) := by
  have c45936 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45937 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45938 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_11
  simp only [← c45936, ← c45937, ← c45938] at e_743_11
  have hr := e_743_11
  linear_combination hr

theorem publicBatchWrapper86_f14515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 51) = a (.wire 75 23) * a (.virt 14766) := by
  have c45939 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45940 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45941 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_12
  simp only [← c45939, ← c45940, ← c45941] at e_743_12
  have hr := e_743_12
  linear_combination hr

theorem publicBatchWrapper86_f14516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 55) = a (.wire 75 23) * a (.virt 14767) := by
  have c45942 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45943 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45944 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_13
  simp only [← c45942, ← c45943, ← c45944] at e_743_13
  have hr := e_743_13
  linear_combination hr

theorem publicBatchWrapper86_f14517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 59) = a (.wire 75 23) * a (.virt 14768) := by
  have c45945 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45946 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45947 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_14
  simp only [← c45945, ← c45946, ← c45947] at e_743_14
  have hr := e_743_14
  linear_combination hr

theorem publicBatchWrapper86_f14518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 63) = a (.wire 75 23) * a (.virt 14769) := by
  have c45948 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45949 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45950 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_15
  simp only [← c45948, ← c45949, ← c45950] at e_743_15
  have hr := e_743_15
  linear_combination hr

theorem publicBatchWrapper86_f14519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 67) = a (.wire 75 59) * a (.virt 14810) := by
  have c45951 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45952 := (publicBatchWrapper86_copies1436 a h).1
  have c45953 := (publicBatchWrapper86_copies1436 a h).2.1
  have e_743_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_16
  simp only [← c45951, ← c45952, ← c45953] at e_743_16
  have hr := e_743_16
  linear_combination hr

theorem publicBatchWrapper86_f14520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 71) = a (.wire 75 59) * a (.virt 14811) := by
  have c45954 := (publicBatchWrapper86_copies1436 a h).2.2.1
  have c45955 := (publicBatchWrapper86_copies1436 a h).2.2.2.1
  have c45956 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.1
  have e_743_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_17
  simp only [← c45954, ← c45955, ← c45956] at e_743_17
  have hr := e_743_17
  linear_combination hr

theorem publicBatchWrapper86_f14521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 75) = a (.wire 75 59) * a (.virt 14812) := by
  have c45957 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.1
  have c45958 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.1
  have c45959 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.1
  have e_743_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_18
  simp only [← c45957, ← c45958, ← c45959] at e_743_18
  have hr := e_743_18
  linear_combination hr

theorem publicBatchWrapper86_f14522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 79) = a (.wire 75 59) * a (.virt 14813) := by
  have c45960 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.1
  have c45961 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.1
  have c45962 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_743_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_19
  simp only [← c45960, ← c45961, ← c45962] at e_743_19
  have hr := e_743_19
  linear_combination hr

theorem publicBatchWrapper86_f14523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 3) = a (.wire 75 59) * a (.virt 14814) := by
  have c45963 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45964 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45965 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_0
  simp only [← c45963, ← c45964, ← c45965] at e_744_0
  have hr := e_744_0
  linear_combination hr

theorem publicBatchWrapper86_f14524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 7) = a (.wire 75 59) * a (.virt 14815) := by
  have c45966 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45967 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45968 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_1
  simp only [← c45966, ← c45967, ← c45968] at e_744_1
  have hr := e_744_1
  linear_combination hr

theorem publicBatchWrapper86_f14525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 11) = a (.wire 75 59) * a (.virt 14816) := by
  have c45969 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45970 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45971 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_2
  simp only [← c45969, ← c45970, ← c45971] at e_744_2
  have hr := e_744_2
  linear_combination hr

theorem publicBatchWrapper86_f14526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 15) = a (.wire 75 59) * a (.virt 14817) := by
  have c45972 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45973 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45974 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_3
  simp only [← c45972, ← c45973, ← c45974] at e_744_3
  have hr := e_744_3
  linear_combination hr

theorem publicBatchWrapper86_f14527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 19) = a (.wire 75 59) * a (.virt 14818) := by
  have c45975 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45976 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45977 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_4
  simp only [← c45975, ← c45976, ← c45977] at e_744_4
  have hr := e_744_4
  linear_combination hr

theorem publicBatchWrapper86_f14528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 23) = a (.wire 75 59) * a (.virt 14819) := by
  have c45978 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45979 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45980 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_5
  simp only [← c45978, ← c45979, ← c45980] at e_744_5
  have hr := e_744_5
  linear_combination hr

theorem publicBatchWrapper86_f14529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 27) = a (.wire 75 59) * a (.virt 14820) := by
  have c45981 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45982 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45983 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_744_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_6
  simp only [← c45981, ← c45982, ← c45983] at e_744_6
  have hr := e_744_6
  linear_combination hr

theorem publicBatchWrapper86_f14530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 31) = a (.wire 75 59) * a (.virt 14821) := by
  have c45984 := (publicBatchWrapper86_copies1437 a h).1
  have c45985 := (publicBatchWrapper86_copies1437 a h).2.1
  have c45986 := (publicBatchWrapper86_copies1437 a h).2.2.1
  have e_744_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_7
  simp only [← c45984, ← c45985, ← c45986] at e_744_7
  have hr := e_744_7
  linear_combination hr

theorem publicBatchWrapper86_f14531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 35) = a (.wire 75 59) * a (.virt 14822) := by
  have c45987 := (publicBatchWrapper86_copies1437 a h).2.2.2.1
  have c45988 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.1
  have c45989 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.1
  have e_744_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_8
  simp only [← c45987, ← c45988, ← c45989] at e_744_8
  have hr := e_744_8
  linear_combination hr

theorem publicBatchWrapper86_f14532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 39) = a (.wire 75 59) * a (.virt 14823) := by
  have c45990 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.1
  have c45991 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.1
  have c45992 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.1
  have e_744_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_9
  simp only [← c45990, ← c45991, ← c45992] at e_744_9
  have hr := e_744_9
  linear_combination hr

theorem publicBatchWrapper86_f14533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 43) = a (.wire 75 59) * a (.virt 14824) := by
  have c45993 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.1
  have c45994 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45995 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_10
  simp only [← c45993, ← c45994, ← c45995] at e_744_10
  have hr := e_744_10
  linear_combination hr

theorem publicBatchWrapper86_f14534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 47) = a (.wire 75 59) * a (.virt 14825) := by
  have c45996 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45997 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45998 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_11
  simp only [← c45996, ← c45997, ← c45998] at e_744_11
  have hr := e_744_11
  linear_combination hr

theorem publicBatchWrapper86_f14535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 51) = a (.wire 75 59) * a (.virt 14826) := by
  have c45999 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46000 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46001 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_12
  simp only [← c45999, ← c46000, ← c46001] at e_744_12
  have hr := e_744_12
  linear_combination hr

theorem publicBatchWrapper86_f14536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 55) = a (.wire 75 59) * a (.virt 14827) := by
  have c46002 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46003 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46004 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_13
  simp only [← c46002, ← c46003, ← c46004] at e_744_13
  have hr := e_744_13
  linear_combination hr

theorem publicBatchWrapper86_f14537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 59) = a (.wire 75 59) * a (.virt 14828) := by
  have c46005 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46006 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46007 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_14
  simp only [← c46005, ← c46006, ← c46007] at e_744_14
  have hr := e_744_14
  linear_combination hr

theorem publicBatchWrapper86_f14538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 63) = a (.wire 75 59) * a (.virt 14829) := by
  have c46008 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46009 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46010 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_15
  simp only [← c46008, ← c46009, ← c46010] at e_744_15
  have hr := e_744_15
  linear_combination hr

theorem publicBatchWrapper86_f14539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 67) = a (.wire 75 59) * a (.virt 14830) := by
  have c46011 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46012 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46013 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_16
  simp only [← c46011, ← c46012, ← c46013] at e_744_16
  have hr := e_744_16
  linear_combination hr

theorem publicBatchWrapper86_f14540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 71) = a (.wire 75 59) * a (.virt 14831) := by
  have c46014 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46015 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46016 := (publicBatchWrapper86_copies1438 a h).1
  have e_744_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_17
  simp only [← c46014, ← c46015, ← c46016] at e_744_17
  have hr := e_744_17
  linear_combination hr

theorem publicBatchWrapper86_f14541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 75) = a (.wire 75 59) * a (.virt 14832) := by
  have c46017 := (publicBatchWrapper86_copies1438 a h).2.1
  have c46018 := (publicBatchWrapper86_copies1438 a h).2.2.1
  have c46019 := (publicBatchWrapper86_copies1438 a h).2.2.2.1
  have e_744_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_18
  simp only [← c46017, ← c46018, ← c46019] at e_744_18
  have hr := e_744_18
  linear_combination hr

theorem publicBatchWrapper86_f14542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 79) = a (.wire 75 59) * a (.virt 14833) := by
  have c46020 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.1
  have c46021 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.1
  have c46022 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.1
  have e_744_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_19
  simp only [← c46020, ← c46021, ← c46022] at e_744_19
  have hr := e_744_19
  linear_combination hr

theorem publicBatchWrapper86_f14543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 3) = a (.wire 75 59) * a (.virt 14834) := by
  have c46023 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.1
  have c46024 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.1
  have c46025 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.1
  have e_745_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_0
  simp only [← c46023, ← c46024, ← c46025] at e_745_0
  have hr := e_745_0
  linear_combination hr

theorem publicBatchWrapper86_f14544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 7) = a (.wire 75 59) * a (.virt 14835) := by
  have c46026 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46027 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46028 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_1
  simp only [← c46026, ← c46027, ← c46028] at e_745_1
  have hr := e_745_1
  linear_combination hr

theorem publicBatchWrapper86_f14545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 11) = a (.wire 75 59) * a (.virt 14836) := by
  have c46029 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46030 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46031 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_2
  simp only [← c46029, ← c46030, ← c46031] at e_745_2
  have hr := e_745_2
  linear_combination hr

theorem publicBatchWrapper86_f14546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 15) = a (.wire 75 59) * a (.virt 14837) := by
  have c46032 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46033 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46034 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_3
  simp only [← c46032, ← c46033, ← c46034] at e_745_3
  have hr := e_745_3
  linear_combination hr

theorem publicBatchWrapper86_f14547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 19) = a (.wire 75 59) * a (.virt 14838) := by
  have c46035 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46036 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46037 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_4
  simp only [← c46035, ← c46036, ← c46037] at e_745_4
  have hr := e_745_4
  linear_combination hr

theorem publicBatchWrapper86_f14548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 23) = a (.wire 75 59) * a (.virt 14839) := by
  have c46038 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46039 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46040 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_5
  simp only [← c46038, ← c46039, ← c46040] at e_745_5
  have hr := e_745_5
  linear_combination hr

theorem publicBatchWrapper86_f14549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 27) = a (.wire 75 59) * a (.virt 14840) := by
  have c46041 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46042 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46043 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_6
  simp only [← c46041, ← c46042, ← c46043] at e_745_6
  have hr := e_745_6
  linear_combination hr

theorem publicBatchWrapper86_f14550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 31) = a (.wire 75 59) * a (.virt 14841) := by
  have c46044 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46045 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46046 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_7
  simp only [← c46044, ← c46045, ← c46046] at e_745_7
  have hr := e_745_7
  linear_combination hr

theorem publicBatchWrapper86_f14551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 35) = a (.wire 75 59) * a (.virt 14842) := by
  have c46047 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46048 := (publicBatchWrapper86_copies1439 a h).1
  have c46049 := (publicBatchWrapper86_copies1439 a h).2.1
  have e_745_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_8
  simp only [← c46047, ← c46048, ← c46049] at e_745_8
  have hr := e_745_8
  linear_combination hr

theorem publicBatchWrapper86_f14552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 39) = a (.wire 75 59) * a (.virt 14843) := by
  have c46050 := (publicBatchWrapper86_copies1439 a h).2.2.1
  have c46051 := (publicBatchWrapper86_copies1439 a h).2.2.2.1
  have c46052 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.1
  have e_745_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_9
  simp only [← c46050, ← c46051, ← c46052] at e_745_9
  have hr := e_745_9
  linear_combination hr

theorem publicBatchWrapper86_f14553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 43) = a (.wire 75 59) * a (.virt 14844) := by
  have c46053 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.1
  have c46054 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.1
  have c46055 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.1
  have e_745_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_10
  simp only [← c46053, ← c46054, ← c46055] at e_745_10
  have hr := e_745_10
  linear_combination hr

theorem publicBatchWrapper86_f14554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 47) = a (.wire 75 59) * a (.virt 14845) := by
  have c46056 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.1
  have c46057 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.1
  have c46058 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_745_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_11
  simp only [← c46056, ← c46057, ← c46058] at e_745_11
  have hr := e_745_11
  linear_combination hr

theorem publicBatchWrapper86_f14555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 51) = a (.wire 75 59) * a (.virt 14846) := by
  have c46059 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46060 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46061 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_12
  simp only [← c46059, ← c46060, ← c46061] at e_745_12
  have hr := e_745_12
  linear_combination hr

theorem publicBatchWrapper86_f14556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 55) = a (.wire 75 59) * a (.virt 14847) := by
  have c46062 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46063 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46064 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_13
  simp only [← c46062, ← c46063, ← c46064] at e_745_13
  have hr := e_745_13
  linear_combination hr

theorem publicBatchWrapper86_f14557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 59) = a (.wire 75 59) * a (.virt 14848) := by
  have c46065 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46066 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46067 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_14
  simp only [← c46065, ← c46066, ← c46067] at e_745_14
  have hr := e_745_14
  linear_combination hr

theorem publicBatchWrapper86_f14558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 63) = a (.wire 75 59) * a (.virt 14849) := by
  have c46068 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46069 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46070 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_15
  simp only [← c46068, ← c46069, ← c46070] at e_745_15
  have hr := e_745_15
  linear_combination hr

theorem publicBatchWrapper86_f14559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 67) = a (.wire 75 59) * a (.virt 14850) := by
  have c46071 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46072 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46073 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_16
  simp only [← c46071, ← c46072, ← c46073] at e_745_16
  have hr := e_745_16
  linear_combination hr

theorem publicBatchWrapper86_f14560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 71) = a (.wire 75 59) * a (.virt 14851) := by
  have c46074 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46075 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46076 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_17
  simp only [← c46074, ← c46075, ← c46076] at e_745_17
  have hr := e_745_17
  linear_combination hr

theorem publicBatchWrapper86_f14561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 75) = a (.wire 75 59) * a (.virt 14852) := by
  have c46077 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46078 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46079 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_745_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_18
  simp only [← c46077, ← c46078, ← c46079] at e_745_18
  have hr := e_745_18
  linear_combination hr

theorem publicBatchWrapper86_f14562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 79) = a (.wire 75 59) * a (.virt 14853) := by
  have c46080 := (publicBatchWrapper86_copies1440 a h).1
  have c46081 := (publicBatchWrapper86_copies1440 a h).2.1
  have c46082 := (publicBatchWrapper86_copies1440 a h).2.2.1
  have e_745_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_19
  simp only [← c46080, ← c46081, ← c46082] at e_745_19
  have hr := e_745_19
  linear_combination hr

theorem publicBatchWrapper86_f14563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 3) = a (.wire 75 59) * a (.virt 14854) := by
  have c46083 := (publicBatchWrapper86_copies1440 a h).2.2.2.1
  have c46084 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.1
  have c46085 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.1
  have e_746_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_0
  simp only [← c46083, ← c46084, ← c46085] at e_746_0
  have hr := e_746_0
  linear_combination hr

theorem publicBatchWrapper86_f14564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 7) = a (.wire 75 59) * a (.virt 14855) := by
  have c46086 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.1
  have c46087 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.1
  have c46088 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.1
  have e_746_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_1
  simp only [← c46086, ← c46087, ← c46088] at e_746_1
  have hr := e_746_1
  linear_combination hr

theorem publicBatchWrapper86_f14565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 11) = a (.wire 75 59) * a (.virt 14856) := by
  have c46089 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.1
  have c46090 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46091 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_2
  simp only [← c46089, ← c46090, ← c46091] at e_746_2
  have hr := e_746_2
  linear_combination hr

theorem publicBatchWrapper86_f14566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 15) = a (.wire 75 59) * a (.virt 14857) := by
  have c46092 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46093 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46094 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_3
  simp only [← c46092, ← c46093, ← c46094] at e_746_3
  have hr := e_746_3
  linear_combination hr

theorem publicBatchWrapper86_f14567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 19) = a (.wire 75 59) * a (.virt 14858) := by
  have c46095 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46096 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46097 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_4
  simp only [← c46095, ← c46096, ← c46097] at e_746_4
  have hr := e_746_4
  linear_combination hr

theorem publicBatchWrapper86_f14568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 23) = a (.wire 75 59) * a (.virt 14859) := by
  have c46098 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46099 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46100 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_5
  simp only [← c46098, ← c46099, ← c46100] at e_746_5
  have hr := e_746_5
  linear_combination hr

theorem publicBatchWrapper86_f14569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 27) = a (.wire 75 59) * a (.virt 14860) := by
  have c46101 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46102 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46103 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_6
  simp only [← c46101, ← c46102, ← c46103] at e_746_6
  have hr := e_746_6
  linear_combination hr

theorem publicBatchWrapper86_f14570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 31) = a (.wire 75 59) * a (.virt 14861) := by
  have c46104 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46105 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46106 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_7
  simp only [← c46104, ← c46105, ← c46106] at e_746_7
  have hr := e_746_7
  linear_combination hr

theorem publicBatchWrapper86_f14571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 35) = a (.wire 75 59) * a (.virt 14862) := by
  have c46107 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46108 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46109 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_8
  simp only [← c46107, ← c46108, ← c46109] at e_746_8
  have hr := e_746_8
  linear_combination hr

theorem publicBatchWrapper86_f14572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 39) = a (.wire 75 59) * a (.virt 14863) := by
  have c46110 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46111 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46112 := (publicBatchWrapper86_copies1441 a h).1
  have e_746_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_9
  simp only [← c46110, ← c46111, ← c46112] at e_746_9
  have hr := e_746_9
  linear_combination hr

theorem publicBatchWrapper86_f14573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 43) = a (.wire 75 59) * a (.virt 14864) := by
  have c46113 := (publicBatchWrapper86_copies1441 a h).2.1
  have c46114 := (publicBatchWrapper86_copies1441 a h).2.2.1
  have c46115 := (publicBatchWrapper86_copies1441 a h).2.2.2.1
  have e_746_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_10
  simp only [← c46113, ← c46114, ← c46115] at e_746_10
  have hr := e_746_10
  linear_combination hr

theorem publicBatchWrapper86_f14574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 47) = a (.wire 75 59) * a (.virt 14865) := by
  have c46116 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.1
  have c46117 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.1
  have c46118 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.1
  have e_746_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_11
  simp only [← c46116, ← c46117, ← c46118] at e_746_11
  have hr := e_746_11
  linear_combination hr

theorem publicBatchWrapper86_f14575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 51) = a (.wire 75 59) * a (.virt 14866) := by
  have c46119 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.1
  have c46120 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.1
  have c46121 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.1
  have e_746_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_12
  simp only [← c46119, ← c46120, ← c46121] at e_746_12
  have hr := e_746_12
  linear_combination hr

theorem publicBatchWrapper86_f14576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 55) = a (.wire 75 59) * a (.virt 14867) := by
  have c46122 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46123 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46124 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_13
  simp only [← c46122, ← c46123, ← c46124] at e_746_13
  have hr := e_746_13
  linear_combination hr

theorem publicBatchWrapper86_f14577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 59) = a (.wire 75 59) * a (.virt 14868) := by
  have c46125 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46126 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46127 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_14
  simp only [← c46125, ← c46126, ← c46127] at e_746_14
  have hr := e_746_14
  linear_combination hr

theorem publicBatchWrapper86_f14578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 63) = a (.wire 75 59) * a (.virt 14869) := by
  have c46128 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46129 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46130 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_15
  simp only [← c46128, ← c46129, ← c46130] at e_746_15
  have hr := e_746_15
  linear_combination hr

theorem publicBatchWrapper86_f14579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 67) = a (.wire 75 59) * a (.virt 14870) := by
  have c46131 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46132 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46133 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_16
  simp only [← c46131, ← c46132, ← c46133] at e_746_16
  have hr := e_746_16
  linear_combination hr

theorem publicBatchWrapper86_f14580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 71) = a (.wire 75 59) * a (.virt 14871) := by
  have c46134 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46135 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46136 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_17
  simp only [← c46134, ← c46135, ← c46136] at e_746_17
  have hr := e_746_17
  linear_combination hr

theorem publicBatchWrapper86_f14581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 75) = a (.wire 75 59) * a (.virt 14872) := by
  have c46137 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46138 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46139 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_18
  simp only [← c46137, ← c46138, ← c46139] at e_746_18
  have hr := e_746_18
  linear_combination hr

theorem publicBatchWrapper86_f14582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 79) = a (.wire 75 59) * a (.virt 14873) := by
  have c46140 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46141 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46142 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_19
  simp only [← c46140, ← c46141, ← c46142] at e_746_19
  have hr := e_746_19
  linear_combination hr

theorem publicBatchWrapper86_f14583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 3) = a (.wire 75 59) * a (.virt 14874) := by
  have c46143 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46144 := (publicBatchWrapper86_copies1442 a h).1
  have c46145 := (publicBatchWrapper86_copies1442 a h).2.1
  have e_747_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_0
  simp only [← c46143, ← c46144, ← c46145] at e_747_0
  have hr := e_747_0
  linear_combination hr

theorem publicBatchWrapper86_f14584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 7) = a (.wire 75 59) * a (.virt 14875) := by
  have c46146 := (publicBatchWrapper86_copies1442 a h).2.2.1
  have c46147 := (publicBatchWrapper86_copies1442 a h).2.2.2.1
  have c46148 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.1
  have e_747_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_1
  simp only [← c46146, ← c46147, ← c46148] at e_747_1
  have hr := e_747_1
  linear_combination hr

theorem publicBatchWrapper86_f14585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 11) = a (.wire 75 59) * a (.virt 14876) := by
  have c46149 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.1
  have c46150 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.1
  have c46151 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.1
  have e_747_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_2
  simp only [← c46149, ← c46150, ← c46151] at e_747_2
  have hr := e_747_2
  linear_combination hr

theorem publicBatchWrapper86_f14586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 15) = a (.wire 75 59) * a (.virt 14877) := by
  have c46152 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.1
  have c46153 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.1
  have c46154 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_747_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_3
  simp only [← c46152, ← c46153, ← c46154] at e_747_3
  have hr := e_747_3
  linear_combination hr

theorem publicBatchWrapper86_f14587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 19) = a (.wire 75 59) * a (.virt 14878) := by
  have c46155 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46156 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46157 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_4
  simp only [← c46155, ← c46156, ← c46157] at e_747_4
  have hr := e_747_4
  linear_combination hr

theorem publicBatchWrapper86_f14588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 23) = a (.wire 75 59) * a (.virt 14879) := by
  have c46158 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46159 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46160 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_5
  simp only [← c46158, ← c46159, ← c46160] at e_747_5
  have hr := e_747_5
  linear_combination hr

theorem publicBatchWrapper86_f14589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 27) = a (.wire 75 59) * a (.virt 14880) := by
  have c46161 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46162 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46163 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_6
  simp only [← c46161, ← c46162, ← c46163] at e_747_6
  have hr := e_747_6
  linear_combination hr

theorem publicBatchWrapper86_f14590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 31) = a (.wire 75 59) * a (.virt 14881) := by
  have c46164 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46165 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46166 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_7
  simp only [← c46164, ← c46165, ← c46166] at e_747_7
  have hr := e_747_7
  linear_combination hr

theorem publicBatchWrapper86_f14591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 35) = a (.wire 75 59) * a (.virt 14882) := by
  have c46167 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46168 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46169 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_8
  simp only [← c46167, ← c46168, ← c46169] at e_747_8
  have hr := e_747_8
  linear_combination hr

theorem publicBatchWrapper86_f14592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 39) = a (.wire 75 59) * a (.virt 14883) := by
  have c46170 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46171 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46172 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_9
  simp only [← c46170, ← c46171, ← c46172] at e_747_9
  have hr := e_747_9
  linear_combination hr

theorem publicBatchWrapper86_f14593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 43) = a (.wire 75 59) * a (.virt 14884) := by
  have c46173 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46174 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46175 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_747_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_10
  simp only [← c46173, ← c46174, ← c46175] at e_747_10
  have hr := e_747_10
  linear_combination hr

theorem publicBatchWrapper86_f14594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 47) = a (.wire 75 59) * a (.virt 14885) := by
  have c46176 := (publicBatchWrapper86_copies1443 a h).1
  have c46177 := (publicBatchWrapper86_copies1443 a h).2.1
  have c46178 := (publicBatchWrapper86_copies1443 a h).2.2.1
  have e_747_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_11
  simp only [← c46176, ← c46177, ← c46178] at e_747_11
  have hr := e_747_11
  linear_combination hr

theorem publicBatchWrapper86_f14595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 51) = a (.wire 75 59) * a (.virt 14886) := by
  have c46179 := (publicBatchWrapper86_copies1443 a h).2.2.2.1
  have c46180 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.1
  have c46181 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.1
  have e_747_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_12
  simp only [← c46179, ← c46180, ← c46181] at e_747_12
  have hr := e_747_12
  linear_combination hr

theorem publicBatchWrapper86_f14596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 55) = a (.wire 75 59) * a (.virt 14887) := by
  have c46182 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.1
  have c46183 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.1
  have c46184 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.1
  have e_747_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_13
  simp only [← c46182, ← c46183, ← c46184] at e_747_13
  have hr := e_747_13
  linear_combination hr

theorem publicBatchWrapper86_f14597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 59) = a (.wire 75 59) * a (.virt 14888) := by
  have c46185 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.1
  have c46186 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46187 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_14
  simp only [← c46185, ← c46186, ← c46187] at e_747_14
  have hr := e_747_14
  linear_combination hr

theorem publicBatchWrapper86_f14598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 63) = a (.wire 75 59) * a (.virt 14889) := by
  have c46188 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46189 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46190 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_15
  simp only [← c46188, ← c46189, ← c46190] at e_747_15
  have hr := e_747_15
  linear_combination hr

theorem publicBatchWrapper86_f14599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 67) = a (.wire 75 59) * a (.virt 14890) := by
  have c46191 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46192 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46193 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_16
  simp only [← c46191, ← c46192, ← c46193] at e_747_16
  have hr := e_747_16
  linear_combination hr

theorem publicBatchWrapper86_f14600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 71) = a (.wire 75 59) * a (.virt 14891) := by
  have c46194 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46195 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46196 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_17
  simp only [← c46194, ← c46195, ← c46196] at e_747_17
  have hr := e_747_17
  linear_combination hr

theorem publicBatchWrapper86_f14601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 75) = a (.wire 75 59) * a (.virt 14892) := by
  have c46197 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46198 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46199 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_18
  simp only [← c46197, ← c46198, ← c46199] at e_747_18
  have hr := e_747_18
  linear_combination hr

theorem publicBatchWrapper86_f14602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 79) = a (.wire 75 59) * a (.virt 14893) := by
  have c46200 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46201 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46202 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_19
  simp only [← c46200, ← c46201, ← c46202] at e_747_19
  have hr := e_747_19
  linear_combination hr

theorem publicBatchWrapper86_f14603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 3) = a (.wire 75 59) * a (.virt 14894) := by
  have c46203 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46204 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46205 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_0
  simp only [← c46203, ← c46204, ← c46205] at e_748_0
  have hr := e_748_0
  linear_combination hr

theorem publicBatchWrapper86_f14604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 7) = a (.wire 75 59) * a (.virt 14895) := by
  have c46206 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46207 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46208 := (publicBatchWrapper86_copies1444 a h).1
  have e_748_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_1
  simp only [← c46206, ← c46207, ← c46208] at e_748_1
  have hr := e_748_1
  linear_combination hr

theorem publicBatchWrapper86_f14605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 11) = a (.wire 75 59) * a (.virt 14896) := by
  have c46209 := (publicBatchWrapper86_copies1444 a h).2.1
  have c46210 := (publicBatchWrapper86_copies1444 a h).2.2.1
  have c46211 := (publicBatchWrapper86_copies1444 a h).2.2.2.1
  have e_748_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_2
  simp only [← c46209, ← c46210, ← c46211] at e_748_2
  have hr := e_748_2
  linear_combination hr

theorem publicBatchWrapper86_f14606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 15) = a (.wire 75 59) * a (.virt 14897) := by
  have c46212 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.1
  have c46213 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.1
  have c46214 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.1
  have e_748_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_3
  simp only [← c46212, ← c46213, ← c46214] at e_748_3
  have hr := e_748_3
  linear_combination hr

theorem publicBatchWrapper86_f14607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 19) = a (.wire 75 59) * a (.virt 14898) := by
  have c46215 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.1
  have c46216 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.1
  have c46217 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.1
  have e_748_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_4
  simp only [← c46215, ← c46216, ← c46217] at e_748_4
  have hr := e_748_4
  linear_combination hr

theorem publicBatchWrapper86_f14608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 23) = a (.wire 75 59) * a (.virt 14899) := by
  have c46218 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46219 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46220 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_5
  simp only [← c46218, ← c46219, ← c46220] at e_748_5
  have hr := e_748_5
  linear_combination hr

theorem publicBatchWrapper86_f14609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 27) = a (.wire 75 59) * a (.virt 14900) := by
  have c46221 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46222 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46223 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_6
  simp only [← c46221, ← c46222, ← c46223] at e_748_6
  have hr := e_748_6
  linear_combination hr

theorem publicBatchWrapper86_f14610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 31) = a (.wire 75 59) * a (.virt 14901) := by
  have c46224 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46225 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46226 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_7
  simp only [← c46224, ← c46225, ← c46226] at e_748_7
  have hr := e_748_7
  linear_combination hr

theorem publicBatchWrapper86_f14611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 35) = a (.wire 75 59) * a (.virt 14902) := by
  have c46227 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46228 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46229 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_8
  simp only [← c46227, ← c46228, ← c46229] at e_748_8
  have hr := e_748_8
  linear_combination hr

theorem publicBatchWrapper86_f14612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 39) = a (.wire 75 59) * a (.virt 14903) := by
  have c46230 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46231 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46232 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_9
  simp only [← c46230, ← c46231, ← c46232] at e_748_9
  have hr := e_748_9
  linear_combination hr

theorem publicBatchWrapper86_f14613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 43) = a (.wire 75 59) * a (.virt 14904) := by
  have c46233 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46234 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46235 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_10
  simp only [← c46233, ← c46234, ← c46235] at e_748_10
  have hr := e_748_10
  linear_combination hr

theorem publicBatchWrapper86_f14614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 47) = a (.wire 75 59) * a (.virt 14905) := by
  have c46236 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46237 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46238 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_11
  simp only [← c46236, ← c46237, ← c46238] at e_748_11
  have hr := e_748_11
  linear_combination hr

theorem publicBatchWrapper86_f14615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 51) = a (.wire 75 59) * a (.virt 14906) := by
  have c46239 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46240 := (publicBatchWrapper86_copies1445 a h).1
  have c46241 := (publicBatchWrapper86_copies1445 a h).2.1
  have e_748_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_12
  simp only [← c46239, ← c46240, ← c46241] at e_748_12
  have hr := e_748_12
  linear_combination hr

theorem publicBatchWrapper86_f14616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 55) = a (.wire 75 59) * a (.virt 14907) := by
  have c46242 := (publicBatchWrapper86_copies1445 a h).2.2.1
  have c46243 := (publicBatchWrapper86_copies1445 a h).2.2.2.1
  have c46244 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.1
  have e_748_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_13
  simp only [← c46242, ← c46243, ← c46244] at e_748_13
  have hr := e_748_13
  linear_combination hr

theorem publicBatchWrapper86_f14617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 59) = a (.wire 75 59) * a (.virt 14908) := by
  have c46245 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.1
  have c46246 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.1
  have c46247 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.1
  have e_748_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_14
  simp only [← c46245, ← c46246, ← c46247] at e_748_14
  have hr := e_748_14
  linear_combination hr

theorem publicBatchWrapper86_f14618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 63) = a (.wire 75 59) * a (.virt 14909) := by
  have c46248 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.1
  have c46249 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.1
  have c46250 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_748_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_15
  simp only [← c46248, ← c46249, ← c46250] at e_748_15
  have hr := e_748_15
  linear_combination hr

theorem publicBatchWrapper86_f14619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 67) = a (.wire 75 59) * a (.virt 14910) := by
  have c46251 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46252 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46253 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_16
  simp only [← c46251, ← c46252, ← c46253] at e_748_16
  have hr := e_748_16
  linear_combination hr

theorem publicBatchWrapper86_f14620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 71) = a (.wire 75 59) * a (.virt 14911) := by
  have c46254 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46255 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46256 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_17
  simp only [← c46254, ← c46255, ← c46256] at e_748_17
  have hr := e_748_17
  linear_combination hr

theorem publicBatchWrapper86_f14621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 75) = a (.wire 75 59) * a (.virt 14912) := by
  have c46257 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46258 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46259 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_18
  simp only [← c46257, ← c46258, ← c46259] at e_748_18
  have hr := e_748_18
  linear_combination hr

theorem publicBatchWrapper86_f14622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 79) = a (.wire 75 59) * a (.virt 14913) := by
  have c46260 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46261 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46262 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_19
  simp only [← c46260, ← c46261, ← c46262] at e_748_19
  have hr := e_748_19
  linear_combination hr

theorem publicBatchWrapper86_f14623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 3) = a (.wire 75 59) * a (.virt 14914) := by
  have c46263 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46264 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46265 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_0
  simp only [← c46263, ← c46264, ← c46265] at e_749_0
  have hr := e_749_0
  linear_combination hr

theorem publicBatchWrapper86_f14624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 7) = a (.wire 75 59) * a (.virt 14915) := by
  have c46266 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46267 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46268 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_1
  simp only [← c46266, ← c46267, ← c46268] at e_749_1
  have hr := e_749_1
  linear_combination hr

theorem publicBatchWrapper86_f14625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 11) = a (.wire 75 59) * a (.virt 14916) := by
  have c46269 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46270 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46271 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_749_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_2
  simp only [← c46269, ← c46270, ← c46271] at e_749_2
  have hr := e_749_2
  linear_combination hr

theorem publicBatchWrapper86_f14626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 15) = a (.wire 75 59) * a (.virt 14917) := by
  have c46272 := (publicBatchWrapper86_copies1446 a h).1
  have c46273 := (publicBatchWrapper86_copies1446 a h).2.1
  have c46274 := (publicBatchWrapper86_copies1446 a h).2.2.1
  have e_749_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_3
  simp only [← c46272, ← c46273, ← c46274] at e_749_3
  have hr := e_749_3
  linear_combination hr

theorem publicBatchWrapper86_f14627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 19) = a (.wire 75 59) * a (.virt 14918) := by
  have c46275 := (publicBatchWrapper86_copies1446 a h).2.2.2.1
  have c46276 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.1
  have c46277 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.1
  have e_749_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_4
  simp only [← c46275, ← c46276, ← c46277] at e_749_4
  have hr := e_749_4
  linear_combination hr

theorem publicBatchWrapper86_f14628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 23) = a (.wire 75 59) * a (.virt 14919) := by
  have c46278 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.1
  have c46279 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.1
  have c46280 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.1
  have e_749_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_5
  simp only [← c46278, ← c46279, ← c46280] at e_749_5
  have hr := e_749_5
  linear_combination hr

theorem publicBatchWrapper86_f14629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 27) = a (.wire 75 59) * a (.virt 14920) := by
  have c46281 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.1
  have c46282 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46283 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_6
  simp only [← c46281, ← c46282, ← c46283] at e_749_6
  have hr := e_749_6
  linear_combination hr

theorem publicBatchWrapper86_f14630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 31) = a (.wire 75 59) * a (.virt 14921) := by
  have c46284 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46285 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46286 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_7
  simp only [← c46284, ← c46285, ← c46286] at e_749_7
  have hr := e_749_7
  linear_combination hr

theorem publicBatchWrapper86_f14631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 35) = a (.wire 75 59) * a (.virt 14922) := by
  have c46287 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46288 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46289 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_8
  simp only [← c46287, ← c46288, ← c46289] at e_749_8
  have hr := e_749_8
  linear_combination hr

theorem publicBatchWrapper86_f14632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 39) = a (.wire 75 59) * a (.virt 14923) := by
  have c46290 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46291 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46292 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_9
  simp only [← c46290, ← c46291, ← c46292] at e_749_9
  have hr := e_749_9
  linear_combination hr

theorem publicBatchWrapper86_f14633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 43) = a (.wire 75 59) * a (.virt 14924) := by
  have c46293 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46294 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46295 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_10
  simp only [← c46293, ← c46294, ← c46295] at e_749_10
  have hr := e_749_10
  linear_combination hr

theorem publicBatchWrapper86_f14634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 47) = a (.wire 75 59) * a (.virt 14925) := by
  have c46296 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46297 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46298 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_11
  simp only [← c46296, ← c46297, ← c46298] at e_749_11
  have hr := e_749_11
  linear_combination hr

theorem publicBatchWrapper86_f14635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 51) = a (.wire 75 59) * a (.virt 14926) := by
  have c46299 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46300 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46301 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_12
  simp only [← c46299, ← c46300, ← c46301] at e_749_12
  have hr := e_749_12
  linear_combination hr

theorem publicBatchWrapper86_f14636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 55) = a (.wire 75 59) * a (.virt 14927) := by
  have c46302 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46303 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46304 := (publicBatchWrapper86_copies1447 a h).1
  have e_749_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_13
  simp only [← c46302, ← c46303, ← c46304] at e_749_13
  have hr := e_749_13
  linear_combination hr

theorem publicBatchWrapper86_f14637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 59) = a (.wire 75 59) * a (.virt 14928) := by
  have c46305 := (publicBatchWrapper86_copies1447 a h).2.1
  have c46306 := (publicBatchWrapper86_copies1447 a h).2.2.1
  have c46307 := (publicBatchWrapper86_copies1447 a h).2.2.2.1
  have e_749_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_14
  simp only [← c46305, ← c46306, ← c46307] at e_749_14
  have hr := e_749_14
  linear_combination hr

theorem publicBatchWrapper86_f14638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 63) = a (.wire 75 59) * a (.virt 14929) := by
  have c46308 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.1
  have c46309 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.1
  have c46310 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.1
  have e_749_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_15
  simp only [← c46308, ← c46309, ← c46310] at e_749_15
  have hr := e_749_15
  linear_combination hr

theorem publicBatchWrapper86_f14639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 67) = a (.wire 75 59) * a (.virt 14930) := by
  have c46311 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.1
  have c46312 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.1
  have c46313 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.1
  have e_749_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_16
  simp only [← c46311, ← c46312, ← c46313] at e_749_16
  have hr := e_749_16
  linear_combination hr

theorem publicBatchWrapper86_f14640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 71) = a (.wire 75 59) * a (.virt 14931) := by
  have c46314 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46315 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46316 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_17
  simp only [← c46314, ← c46315, ← c46316] at e_749_17
  have hr := e_749_17
  linear_combination hr

theorem publicBatchWrapper86_f14641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 75) = a (.wire 75 59) * a (.virt 14932) := by
  have c46317 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46318 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46319 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_18
  simp only [← c46317, ← c46318, ← c46319] at e_749_18
  have hr := e_749_18
  linear_combination hr

theorem publicBatchWrapper86_f14642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 79) = a (.wire 75 59) * a (.virt 14933) := by
  have c46320 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46321 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46322 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_19
  simp only [← c46320, ← c46321, ← c46322] at e_749_19
  have hr := e_749_19
  linear_combination hr

theorem publicBatchWrapper86_f14643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 3) = a (.wire 75 59) * a (.virt 14934) := by
  have c46323 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46324 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46325 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_0
  simp only [← c46323, ← c46324, ← c46325] at e_750_0
  have hr := e_750_0
  linear_combination hr

theorem publicBatchWrapper86_f14644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 7) = a (.wire 75 59) * a (.virt 14935) := by
  have c46326 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46327 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46328 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_1
  simp only [← c46326, ← c46327, ← c46328] at e_750_1
  have hr := e_750_1
  linear_combination hr

theorem publicBatchWrapper86_f14645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 11) = a (.wire 75 59) * a (.virt 14936) := by
  have c46329 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46330 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46331 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_2
  simp only [← c46329, ← c46330, ← c46331] at e_750_2
  have hr := e_750_2
  linear_combination hr

theorem publicBatchWrapper86_f14646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 15) = a (.wire 75 59) * a (.virt 14937) := by
  have c46332 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46333 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46334 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_3
  simp only [← c46332, ← c46333, ← c46334] at e_750_3
  have hr := e_750_3
  linear_combination hr

theorem publicBatchWrapper86_f14647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 19) = a (.wire 75 59) * a (.virt 14938) := by
  have c46335 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46336 := (publicBatchWrapper86_copies1448 a h).1
  have c46337 := (publicBatchWrapper86_copies1448 a h).2.1
  have e_750_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_4
  simp only [← c46335, ← c46336, ← c46337] at e_750_4
  have hr := e_750_4
  linear_combination hr

theorem publicBatchWrapper86_f14648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 23) = a (.wire 75 59) * a (.virt 14939) := by
  have c46338 := (publicBatchWrapper86_copies1448 a h).2.2.1
  have c46339 := (publicBatchWrapper86_copies1448 a h).2.2.2.1
  have c46340 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.1
  have e_750_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_5
  simp only [← c46338, ← c46339, ← c46340] at e_750_5
  have hr := e_750_5
  linear_combination hr

theorem publicBatchWrapper86_f14649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 27) = a (.wire 75 59) * a (.virt 14940) := by
  have c46341 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.1
  have c46342 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.1
  have c46343 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.1
  have e_750_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_6
  simp only [← c46341, ← c46342, ← c46343] at e_750_6
  have hr := e_750_6
  linear_combination hr

theorem publicBatchWrapper86_f14650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 31) = a (.wire 75 59) * a (.virt 14941) := by
  have c46344 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.1
  have c46345 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.1
  have c46346 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_750_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_7
  simp only [← c46344, ← c46345, ← c46346] at e_750_7
  have hr := e_750_7
  linear_combination hr

theorem publicBatchWrapper86_f14651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 35) = a (.wire 75 59) * a (.virt 14942) := by
  have c46347 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46348 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46349 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_8
  simp only [← c46347, ← c46348, ← c46349] at e_750_8
  have hr := e_750_8
  linear_combination hr

theorem publicBatchWrapper86_f14652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 39) = a (.wire 75 59) * a (.virt 14943) := by
  have c46350 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46351 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46352 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_9
  simp only [← c46350, ← c46351, ← c46352] at e_750_9
  have hr := e_750_9
  linear_combination hr

theorem publicBatchWrapper86_f14653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 43) = a (.wire 75 59) * a (.virt 14944) := by
  have c46353 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46354 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46355 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_10
  simp only [← c46353, ← c46354, ← c46355] at e_750_10
  have hr := e_750_10
  linear_combination hr

theorem publicBatchWrapper86_f14654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 47) = a (.wire 75 59) * a (.virt 14945) := by
  have c46356 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46357 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46358 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_11
  simp only [← c46356, ← c46357, ← c46358] at e_750_11
  have hr := e_750_11
  linear_combination hr

theorem publicBatchWrapper86_f14655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 51) = a (.wire 75 59) * a (.virt 14946) := by
  have c46359 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46360 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46361 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_12
  simp only [← c46359, ← c46360, ← c46361] at e_750_12
  have hr := e_750_12
  linear_combination hr

theorem publicBatchWrapper86_f14656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 55) = a (.wire 75 59) * a (.virt 14947) := by
  have c46362 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46363 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46364 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_13
  simp only [← c46362, ← c46363, ← c46364] at e_750_13
  have hr := e_750_13
  linear_combination hr

theorem publicBatchWrapper86_f14657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 59) = a (.wire 75 59) * a (.virt 14948) := by
  have c46365 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46366 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46367 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_750_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_14
  simp only [← c46365, ← c46366, ← c46367] at e_750_14
  have hr := e_750_14
  linear_combination hr

theorem publicBatchWrapper86_f14658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 63) = a (.wire 75 59) * a (.virt 14949) := by
  have c46368 := (publicBatchWrapper86_copies1449 a h).1
  have c46369 := (publicBatchWrapper86_copies1449 a h).2.1
  have c46370 := (publicBatchWrapper86_copies1449 a h).2.2.1
  have e_750_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_15
  simp only [← c46368, ← c46369, ← c46370] at e_750_15
  have hr := e_750_15
  linear_combination hr

theorem publicBatchWrapper86_f14659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 67) = a (.wire 75 59) * a (.virt 14950) := by
  have c46371 := (publicBatchWrapper86_copies1449 a h).2.2.2.1
  have c46372 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.1
  have c46373 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.1
  have e_750_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_16
  simp only [← c46371, ← c46372, ← c46373] at e_750_16
  have hr := e_750_16
  linear_combination hr

theorem publicBatchWrapper86_f14660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 71) = a (.wire 75 59) * a (.virt 14951) := by
  have c46374 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.1
  have c46375 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.1
  have c46376 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.1
  have e_750_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_17
  simp only [← c46374, ← c46375, ← c46376] at e_750_17
  have hr := e_750_17
  linear_combination hr

theorem publicBatchWrapper86_f14661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 75) = a (.wire 75 59) * a (.virt 14952) := by
  have c46377 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.1
  have c46378 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46379 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_18
  simp only [← c46377, ← c46378, ← c46379] at e_750_18
  have hr := e_750_18
  linear_combination hr

theorem publicBatchWrapper86_f14662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 79) = a (.wire 75 59) * a (.virt 14953) := by
  have c46380 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46381 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46382 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_19
  simp only [← c46380, ← c46381, ← c46382] at e_750_19
  have hr := e_750_19
  linear_combination hr

theorem publicBatchWrapper86_f14663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 3) = a (.wire 75 59) * a (.virt 14954) := by
  have c46383 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46384 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46385 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_0
  simp only [← c46383, ← c46384, ← c46385] at e_751_0
  have hr := e_751_0
  linear_combination hr

theorem publicBatchWrapper86_f14664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 7) = a (.wire 75 59) * a (.virt 14955) := by
  have c46386 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46387 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46388 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_1
  simp only [← c46386, ← c46387, ← c46388] at e_751_1
  have hr := e_751_1
  linear_combination hr

theorem publicBatchWrapper86_f14665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 11) = a (.wire 75 59) * a (.virt 14956) := by
  have c46389 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46390 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46391 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_2
  simp only [← c46389, ← c46390, ← c46391] at e_751_2
  have hr := e_751_2
  linear_combination hr

theorem publicBatchWrapper86_f14666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 15) = a (.wire 75 59) * a (.virt 14957) := by
  have c46392 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46393 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46394 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_3
  simp only [← c46392, ← c46393, ← c46394] at e_751_3
  have hr := e_751_3
  linear_combination hr

theorem publicBatchWrapper86_f14667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 19) = a (.wire 75 59) * a (.virt 14958) := by
  have c46395 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46396 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46397 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_4
  simp only [← c46395, ← c46396, ← c46397] at e_751_4
  have hr := e_751_4
  linear_combination hr

theorem publicBatchWrapper86_f14668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 23) = a (.wire 75 59) * a (.virt 14959) := by
  have c46398 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46399 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46400 := (publicBatchWrapper86_copies1450 a h).1
  have e_751_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_5
  simp only [← c46398, ← c46399, ← c46400] at e_751_5
  have hr := e_751_5
  linear_combination hr

theorem publicBatchWrapper86_f14669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 27) = a (.wire 75 59) * a (.virt 14960) := by
  have c46401 := (publicBatchWrapper86_copies1450 a h).2.1
  have c46402 := (publicBatchWrapper86_copies1450 a h).2.2.1
  have c46403 := (publicBatchWrapper86_copies1450 a h).2.2.2.1
  have e_751_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_6
  simp only [← c46401, ← c46402, ← c46403] at e_751_6
  have hr := e_751_6
  linear_combination hr

theorem publicBatchWrapper86_f14670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 31) = a (.wire 75 59) * a (.virt 14961) := by
  have c46404 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.1
  have c46405 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.1
  have c46406 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.1
  have e_751_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_7
  simp only [← c46404, ← c46405, ← c46406] at e_751_7
  have hr := e_751_7
  linear_combination hr

theorem publicBatchWrapper86_f14671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 35) = a (.wire 75 59) * a (.virt 14962) := by
  have c46407 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.1
  have c46408 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.1
  have c46409 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.1
  have e_751_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_8
  simp only [← c46407, ← c46408, ← c46409] at e_751_8
  have hr := e_751_8
  linear_combination hr

theorem publicBatchWrapper86_f14672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 39) = a (.wire 75 59) * a (.virt 14963) := by
  have c46410 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46411 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46412 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_9
  simp only [← c46410, ← c46411, ← c46412] at e_751_9
  have hr := e_751_9
  linear_combination hr

theorem publicBatchWrapper86_f14673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 43) = a (.wire 75 59) * a (.virt 14964) := by
  have c46413 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46414 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46415 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_10
  simp only [← c46413, ← c46414, ← c46415] at e_751_10
  have hr := e_751_10
  linear_combination hr

theorem publicBatchWrapper86_f14674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 47) = a (.wire 75 59) * a (.virt 14965) := by
  have c46416 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46417 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46418 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_11
  simp only [← c46416, ← c46417, ← c46418] at e_751_11
  have hr := e_751_11
  linear_combination hr

theorem publicBatchWrapper86_f14675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 51) = a (.wire 75 59) * a (.virt 14966) := by
  have c46419 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46420 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46421 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_12
  simp only [← c46419, ← c46420, ← c46421] at e_751_12
  have hr := e_751_12
  linear_combination hr

theorem publicBatchWrapper86_f14676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 55) = a (.wire 75 59) * a (.virt 14967) := by
  have c46422 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46423 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46424 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_13
  simp only [← c46422, ← c46423, ← c46424] at e_751_13
  have hr := e_751_13
  linear_combination hr

theorem publicBatchWrapper86_f14677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 59) = a (.wire 75 59) * a (.virt 14968) := by
  have c46425 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46426 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46427 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_14
  simp only [← c46425, ← c46426, ← c46427] at e_751_14
  have hr := e_751_14
  linear_combination hr

theorem publicBatchWrapper86_f14678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 63) = a (.wire 75 59) * a (.virt 14969) := by
  have c46428 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46429 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46430 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_15
  simp only [← c46428, ← c46429, ← c46430] at e_751_15
  have hr := e_751_15
  linear_combination hr

theorem publicBatchWrapper86_f14679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 67) = a (.wire 77 15) * a (.virt 15010) := by
  have c46431 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46432 := (publicBatchWrapper86_copies1451 a h).1
  have c46433 := (publicBatchWrapper86_copies1451 a h).2.1
  have e_751_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_16
  simp only [← c46431, ← c46432, ← c46433] at e_751_16
  have hr := e_751_16
  linear_combination hr

theorem publicBatchWrapper86_f14680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 71) = a (.wire 77 15) * a (.virt 15011) := by
  have c46434 := (publicBatchWrapper86_copies1451 a h).2.2.1
  have c46435 := (publicBatchWrapper86_copies1451 a h).2.2.2.1
  have c46436 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.1
  have e_751_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_17
  simp only [← c46434, ← c46435, ← c46436] at e_751_17
  have hr := e_751_17
  linear_combination hr

theorem publicBatchWrapper86_f14681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 75) = a (.wire 77 15) * a (.virt 15012) := by
  have c46437 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.1
  have c46438 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.1
  have c46439 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.1
  have e_751_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_18
  simp only [← c46437, ← c46438, ← c46439] at e_751_18
  have hr := e_751_18
  linear_combination hr

theorem publicBatchWrapper86_f14682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 79) = a (.wire 77 15) * a (.virt 15013) := by
  have c46440 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.1
  have c46441 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.1
  have c46442 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_751_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_19
  simp only [← c46440, ← c46441, ← c46442] at e_751_19
  have hr := e_751_19
  linear_combination hr

theorem publicBatchWrapper86_f14683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 3) = a (.wire 77 15) * a (.virt 15014) := by
  have c46443 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46444 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46445 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_0
  simp only [← c46443, ← c46444, ← c46445] at e_752_0
  have hr := e_752_0
  linear_combination hr

theorem publicBatchWrapper86_f14684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 7) = a (.wire 77 15) * a (.virt 15015) := by
  have c46446 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46447 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46448 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_1
  simp only [← c46446, ← c46447, ← c46448] at e_752_1
  have hr := e_752_1
  linear_combination hr

theorem publicBatchWrapper86_f14685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 11) = a (.wire 77 15) * a (.virt 15016) := by
  have c46449 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46450 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46451 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_2
  simp only [← c46449, ← c46450, ← c46451] at e_752_2
  have hr := e_752_2
  linear_combination hr

theorem publicBatchWrapper86_f14686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 15) = a (.wire 77 15) * a (.virt 15017) := by
  have c46452 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46453 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46454 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_3
  simp only [← c46452, ← c46453, ← c46454] at e_752_3
  have hr := e_752_3
  linear_combination hr

theorem publicBatchWrapper86_f14687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 19) = a (.wire 77 15) * a (.virt 15018) := by
  have c46455 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46456 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46457 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_4
  simp only [← c46455, ← c46456, ← c46457] at e_752_4
  have hr := e_752_4
  linear_combination hr

theorem publicBatchWrapper86_f14688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 23) = a (.wire 77 15) * a (.virt 15019) := by
  have c46458 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46459 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46460 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_5
  simp only [← c46458, ← c46459, ← c46460] at e_752_5
  have hr := e_752_5
  linear_combination hr

theorem publicBatchWrapper86_f14689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 27) = a (.wire 77 15) * a (.virt 15020) := by
  have c46461 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46462 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46463 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_752_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_6
  simp only [← c46461, ← c46462, ← c46463] at e_752_6
  have hr := e_752_6
  linear_combination hr

theorem publicBatchWrapper86_f14690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 31) = a (.wire 77 15) * a (.virt 15021) := by
  have c46464 := (publicBatchWrapper86_copies1452 a h).1
  have c46465 := (publicBatchWrapper86_copies1452 a h).2.1
  have c46466 := (publicBatchWrapper86_copies1452 a h).2.2.1
  have e_752_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_7
  simp only [← c46464, ← c46465, ← c46466] at e_752_7
  have hr := e_752_7
  linear_combination hr

theorem publicBatchWrapper86_f14691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 35) = a (.wire 77 15) * a (.virt 15022) := by
  have c46467 := (publicBatchWrapper86_copies1452 a h).2.2.2.1
  have c46468 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.1
  have c46469 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.1
  have e_752_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_8
  simp only [← c46467, ← c46468, ← c46469] at e_752_8
  have hr := e_752_8
  linear_combination hr

theorem publicBatchWrapper86_f14692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 39) = a (.wire 77 15) * a (.virt 15023) := by
  have c46470 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.1
  have c46471 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.1
  have c46472 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.1
  have e_752_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_9
  simp only [← c46470, ← c46471, ← c46472] at e_752_9
  have hr := e_752_9
  linear_combination hr

theorem publicBatchWrapper86_f14693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 43) = a (.wire 77 15) * a (.virt 15024) := by
  have c46473 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.1
  have c46474 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46475 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_10
  simp only [← c46473, ← c46474, ← c46475] at e_752_10
  have hr := e_752_10
  linear_combination hr

theorem publicBatchWrapper86_f14694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 47) = a (.wire 77 15) * a (.virt 15025) := by
  have c46476 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46477 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46478 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_11
  simp only [← c46476, ← c46477, ← c46478] at e_752_11
  have hr := e_752_11
  linear_combination hr

theorem publicBatchWrapper86_f14695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 51) = a (.wire 77 15) * a (.virt 15026) := by
  have c46479 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46480 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46481 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_12
  simp only [← c46479, ← c46480, ← c46481] at e_752_12
  have hr := e_752_12
  linear_combination hr

theorem publicBatchWrapper86_f14696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 55) = a (.wire 77 15) * a (.virt 15027) := by
  have c46482 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46483 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46484 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_13
  simp only [← c46482, ← c46483, ← c46484] at e_752_13
  have hr := e_752_13
  linear_combination hr

theorem publicBatchWrapper86_f14697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 59) = a (.wire 77 15) * a (.virt 15028) := by
  have c46485 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46486 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46487 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_14
  simp only [← c46485, ← c46486, ← c46487] at e_752_14
  have hr := e_752_14
  linear_combination hr

theorem publicBatchWrapper86_f14698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 63) = a (.wire 77 15) * a (.virt 15029) := by
  have c46488 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46489 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46490 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_15
  simp only [← c46488, ← c46489, ← c46490] at e_752_15
  have hr := e_752_15
  linear_combination hr

theorem publicBatchWrapper86_f14699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 67) = a (.wire 77 15) * a (.virt 15030) := by
  have c46491 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46492 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46493 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_16
  simp only [← c46491, ← c46492, ← c46493] at e_752_16
  have hr := e_752_16
  linear_combination hr

theorem publicBatchWrapper86_f14700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 71) = a (.wire 77 15) * a (.virt 15031) := by
  have c46494 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46495 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46496 := (publicBatchWrapper86_copies1453 a h).1
  have e_752_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_17
  simp only [← c46494, ← c46495, ← c46496] at e_752_17
  have hr := e_752_17
  linear_combination hr

theorem publicBatchWrapper86_f14701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 75) = a (.wire 77 15) * a (.virt 15032) := by
  have c46497 := (publicBatchWrapper86_copies1453 a h).2.1
  have c46498 := (publicBatchWrapper86_copies1453 a h).2.2.1
  have c46499 := (publicBatchWrapper86_copies1453 a h).2.2.2.1
  have e_752_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_18
  simp only [← c46497, ← c46498, ← c46499] at e_752_18
  have hr := e_752_18
  linear_combination hr

theorem publicBatchWrapper86_f14702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 79) = a (.wire 77 15) * a (.virt 15033) := by
  have c46500 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.1
  have c46501 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.1
  have c46502 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.1
  have e_752_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_19
  simp only [← c46500, ← c46501, ← c46502] at e_752_19
  have hr := e_752_19
  linear_combination hr

theorem publicBatchWrapper86_f14703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 3) = a (.wire 77 15) * a (.virt 15034) := by
  have c46503 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.1
  have c46504 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.1
  have c46505 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.1
  have e_753_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_0
  simp only [← c46503, ← c46504, ← c46505] at e_753_0
  have hr := e_753_0
  linear_combination hr

theorem publicBatchWrapper86_f14704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 7) = a (.wire 77 15) * a (.virt 15035) := by
  have c46506 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46507 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46508 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_1
  simp only [← c46506, ← c46507, ← c46508] at e_753_1
  have hr := e_753_1
  linear_combination hr

theorem publicBatchWrapper86_f14705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 11) = a (.wire 77 15) * a (.virt 15036) := by
  have c46509 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46510 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46511 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_2
  simp only [← c46509, ← c46510, ← c46511] at e_753_2
  have hr := e_753_2
  linear_combination hr

theorem publicBatchWrapper86_f14706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 15) = a (.wire 77 15) * a (.virt 15037) := by
  have c46512 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46513 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46514 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_3
  simp only [← c46512, ← c46513, ← c46514] at e_753_3
  have hr := e_753_3
  linear_combination hr

theorem publicBatchWrapper86_f14707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 19) = a (.wire 77 15) * a (.virt 15038) := by
  have c46515 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46516 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46517 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_4
  simp only [← c46515, ← c46516, ← c46517] at e_753_4
  have hr := e_753_4
  linear_combination hr

theorem publicBatchWrapper86_f14708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 23) = a (.wire 77 15) * a (.virt 15039) := by
  have c46518 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46519 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46520 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_5
  simp only [← c46518, ← c46519, ← c46520] at e_753_5
  have hr := e_753_5
  linear_combination hr

theorem publicBatchWrapper86_f14709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 27) = a (.wire 77 15) * a (.virt 15040) := by
  have c46521 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46522 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46523 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_6
  simp only [← c46521, ← c46522, ← c46523] at e_753_6
  have hr := e_753_6
  linear_combination hr

theorem publicBatchWrapper86_f14710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 31) = a (.wire 77 15) * a (.virt 15041) := by
  have c46524 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46525 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46526 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_7
  simp only [← c46524, ← c46525, ← c46526] at e_753_7
  have hr := e_753_7
  linear_combination hr

end Plonky2Spec.Generated
