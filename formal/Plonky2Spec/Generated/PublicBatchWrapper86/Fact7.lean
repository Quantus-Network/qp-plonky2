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

theorem publicBatchWrapper86_f6711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 35) = a (.wire 26 55) * a (.virt 5042) := by
  have c22527 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22528 := (publicBatchWrapper86_copies704 a h).1
  have c22529 := (publicBatchWrapper86_copies704 a h).2.1
  have e_353_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_8
  simp only [← c22527, ← c22528, ← c22529] at e_353_8
  have hr := e_353_8
  linear_combination hr

theorem publicBatchWrapper86_f6712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 39) = a (.wire 26 55) * a (.virt 5043) := by
  have c22530 := (publicBatchWrapper86_copies704 a h).2.2.1
  have c22531 := (publicBatchWrapper86_copies704 a h).2.2.2.1
  have c22532 := (publicBatchWrapper86_copies704 a h).2.2.2.2.1
  have e_353_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_9
  simp only [← c22530, ← c22531, ← c22532] at e_353_9
  have hr := e_353_9
  linear_combination hr

theorem publicBatchWrapper86_f6713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 43) = a (.wire 26 55) * a (.virt 5044) := by
  have c22533 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.1
  have c22534 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.1
  have c22535 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.1
  have e_353_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_10
  simp only [← c22533, ← c22534, ← c22535] at e_353_10
  have hr := e_353_10
  linear_combination hr

theorem publicBatchWrapper86_f6714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 47) = a (.wire 26 55) * a (.virt 5045) := by
  have c22536 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.1
  have c22537 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.1
  have c22538 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_353_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_11
  simp only [← c22536, ← c22537, ← c22538] at e_353_11
  have hr := e_353_11
  linear_combination hr

theorem publicBatchWrapper86_f6715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 51) = a (.wire 26 55) * a (.virt 5046) := by
  have c22539 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22540 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22541 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_12
  simp only [← c22539, ← c22540, ← c22541] at e_353_12
  have hr := e_353_12
  linear_combination hr

theorem publicBatchWrapper86_f6716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 55) = a (.wire 26 55) * a (.virt 5047) := by
  have c22542 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22543 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22544 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_13
  simp only [← c22542, ← c22543, ← c22544] at e_353_13
  have hr := e_353_13
  linear_combination hr

theorem publicBatchWrapper86_f6717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 59) = a (.wire 26 55) * a (.virt 5048) := by
  have c22545 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22546 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22547 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_14
  simp only [← c22545, ← c22546, ← c22547] at e_353_14
  have hr := e_353_14
  linear_combination hr

theorem publicBatchWrapper86_f6718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 63) = a (.wire 26 55) * a (.virt 5049) := by
  have c22548 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22549 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22550 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_15
  simp only [← c22548, ← c22549, ← c22550] at e_353_15
  have hr := e_353_15
  linear_combination hr

theorem publicBatchWrapper86_f6719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 67) = a (.wire 26 55) * a (.virt 5050) := by
  have c22551 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22552 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22553 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_16
  simp only [← c22551, ← c22552, ← c22553] at e_353_16
  have hr := e_353_16
  linear_combination hr

theorem publicBatchWrapper86_f6720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 71) = a (.wire 26 55) * a (.virt 5051) := by
  have c22554 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22555 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22556 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_17
  simp only [← c22554, ← c22555, ← c22556] at e_353_17
  have hr := e_353_17
  linear_combination hr

theorem publicBatchWrapper86_f6721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 75) = a (.wire 26 55) * a (.virt 5052) := by
  have c22557 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22558 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22559 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_353_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_18
  simp only [← c22557, ← c22558, ← c22559] at e_353_18
  have hr := e_353_18
  linear_combination hr

theorem publicBatchWrapper86_f6722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 79) = a (.wire 26 55) * a (.virt 5053) := by
  have c22560 := (publicBatchWrapper86_copies705 a h).1
  have c22561 := (publicBatchWrapper86_copies705 a h).2.1
  have c22562 := (publicBatchWrapper86_copies705 a h).2.2.1
  have e_353_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_19
  simp only [← c22560, ← c22561, ← c22562] at e_353_19
  have hr := e_353_19
  linear_combination hr

theorem publicBatchWrapper86_f6723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 3) = a (.wire 26 55) * a (.virt 5054) := by
  have c22563 := (publicBatchWrapper86_copies705 a h).2.2.2.1
  have c22564 := (publicBatchWrapper86_copies705 a h).2.2.2.2.1
  have c22565 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.1
  have e_354_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_0
  simp only [← c22563, ← c22564, ← c22565] at e_354_0
  have hr := e_354_0
  linear_combination hr

theorem publicBatchWrapper86_f6724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 7) = a (.wire 26 55) * a (.virt 5055) := by
  have c22566 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.1
  have c22567 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.1
  have c22568 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.1
  have e_354_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_1
  simp only [← c22566, ← c22567, ← c22568] at e_354_1
  have hr := e_354_1
  linear_combination hr

theorem publicBatchWrapper86_f6725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 11) = a (.wire 26 55) * a (.virt 5056) := by
  have c22569 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.1
  have c22570 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22571 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_2
  simp only [← c22569, ← c22570, ← c22571] at e_354_2
  have hr := e_354_2
  linear_combination hr

theorem publicBatchWrapper86_f6726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 15) = a (.wire 26 55) * a (.virt 5057) := by
  have c22572 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22573 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22574 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_3
  simp only [← c22572, ← c22573, ← c22574] at e_354_3
  have hr := e_354_3
  linear_combination hr

theorem publicBatchWrapper86_f6727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 19) = a (.wire 26 55) * a (.virt 5058) := by
  have c22575 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22576 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22577 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_4
  simp only [← c22575, ← c22576, ← c22577] at e_354_4
  have hr := e_354_4
  linear_combination hr

theorem publicBatchWrapper86_f6728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 23) = a (.wire 26 55) * a (.virt 5059) := by
  have c22578 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22579 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22580 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_5
  simp only [← c22578, ← c22579, ← c22580] at e_354_5
  have hr := e_354_5
  linear_combination hr

theorem publicBatchWrapper86_f6729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 27) = a (.wire 26 55) * a (.virt 5060) := by
  have c22581 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22582 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22583 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_6
  simp only [← c22581, ← c22582, ← c22583] at e_354_6
  have hr := e_354_6
  linear_combination hr

theorem publicBatchWrapper86_f6730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 31) = a (.wire 26 55) * a (.virt 5061) := by
  have c22584 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22585 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22586 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_7
  simp only [← c22584, ← c22585, ← c22586] at e_354_7
  have hr := e_354_7
  linear_combination hr

theorem publicBatchWrapper86_f6731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 35) = a (.wire 26 55) * a (.virt 5062) := by
  have c22587 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22588 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22589 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_8
  simp only [← c22587, ← c22588, ← c22589] at e_354_8
  have hr := e_354_8
  linear_combination hr

theorem publicBatchWrapper86_f6732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 39) = a (.wire 26 55) * a (.virt 5063) := by
  have c22590 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22591 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22592 := (publicBatchWrapper86_copies706 a h).1
  have e_354_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_9
  simp only [← c22590, ← c22591, ← c22592] at e_354_9
  have hr := e_354_9
  linear_combination hr

theorem publicBatchWrapper86_f6733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 43) = a (.wire 26 55) * a (.virt 5064) := by
  have c22593 := (publicBatchWrapper86_copies706 a h).2.1
  have c22594 := (publicBatchWrapper86_copies706 a h).2.2.1
  have c22595 := (publicBatchWrapper86_copies706 a h).2.2.2.1
  have e_354_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_10
  simp only [← c22593, ← c22594, ← c22595] at e_354_10
  have hr := e_354_10
  linear_combination hr

theorem publicBatchWrapper86_f6734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 47) = a (.wire 26 55) * a (.virt 5065) := by
  have c22596 := (publicBatchWrapper86_copies706 a h).2.2.2.2.1
  have c22597 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.1
  have c22598 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.1
  have e_354_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_11
  simp only [← c22596, ← c22597, ← c22598] at e_354_11
  have hr := e_354_11
  linear_combination hr

theorem publicBatchWrapper86_f6735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 51) = a (.wire 26 55) * a (.virt 5066) := by
  have c22599 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.1
  have c22600 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.1
  have c22601 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.1
  have e_354_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_12
  simp only [← c22599, ← c22600, ← c22601] at e_354_12
  have hr := e_354_12
  linear_combination hr

theorem publicBatchWrapper86_f6736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 55) = a (.wire 26 55) * a (.virt 5067) := by
  have c22602 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22603 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22604 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_13
  simp only [← c22602, ← c22603, ← c22604] at e_354_13
  have hr := e_354_13
  linear_combination hr

theorem publicBatchWrapper86_f6737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 59) = a (.wire 26 55) * a (.virt 5068) := by
  have c22605 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22606 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22607 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_14
  simp only [← c22605, ← c22606, ← c22607] at e_354_14
  have hr := e_354_14
  linear_combination hr

theorem publicBatchWrapper86_f6738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 63) = a (.wire 26 55) * a (.virt 5069) := by
  have c22608 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22609 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22610 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_15
  simp only [← c22608, ← c22609, ← c22610] at e_354_15
  have hr := e_354_15
  linear_combination hr

theorem publicBatchWrapper86_f6739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 67) = a (.wire 26 55) * a (.virt 5070) := by
  have c22611 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22612 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22613 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_16
  simp only [← c22611, ← c22612, ← c22613] at e_354_16
  have hr := e_354_16
  linear_combination hr

theorem publicBatchWrapper86_f6740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 71) = a (.wire 26 55) * a (.virt 5071) := by
  have c22614 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22615 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22616 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_17
  simp only [← c22614, ← c22615, ← c22616] at e_354_17
  have hr := e_354_17
  linear_combination hr

theorem publicBatchWrapper86_f6741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 75) = a (.wire 26 55) * a (.virt 5072) := by
  have c22617 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22618 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22619 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_18
  simp only [← c22617, ← c22618, ← c22619] at e_354_18
  have hr := e_354_18
  linear_combination hr

theorem publicBatchWrapper86_f6742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 79) = a (.wire 26 55) * a (.virt 5073) := by
  have c22620 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22621 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22622 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_19
  simp only [← c22620, ← c22621, ← c22622] at e_354_19
  have hr := e_354_19
  linear_combination hr

theorem publicBatchWrapper86_f6743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 3) = a (.wire 26 55) * a (.virt 5074) := by
  have c22623 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22624 := (publicBatchWrapper86_copies707 a h).1
  have c22625 := (publicBatchWrapper86_copies707 a h).2.1
  have e_355_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_0
  simp only [← c22623, ← c22624, ← c22625] at e_355_0
  have hr := e_355_0
  linear_combination hr

theorem publicBatchWrapper86_f6744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 7) = a (.wire 26 55) * a (.virt 5075) := by
  have c22626 := (publicBatchWrapper86_copies707 a h).2.2.1
  have c22627 := (publicBatchWrapper86_copies707 a h).2.2.2.1
  have c22628 := (publicBatchWrapper86_copies707 a h).2.2.2.2.1
  have e_355_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_1
  simp only [← c22626, ← c22627, ← c22628] at e_355_1
  have hr := e_355_1
  linear_combination hr

theorem publicBatchWrapper86_f6745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 11) = a (.wire 26 55) * a (.virt 5076) := by
  have c22629 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.1
  have c22630 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.1
  have c22631 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.1
  have e_355_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_2
  simp only [← c22629, ← c22630, ← c22631] at e_355_2
  have hr := e_355_2
  linear_combination hr

theorem publicBatchWrapper86_f6746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 15) = a (.wire 26 55) * a (.virt 5077) := by
  have c22632 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.1
  have c22633 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.1
  have c22634 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_355_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_3
  simp only [← c22632, ← c22633, ← c22634] at e_355_3
  have hr := e_355_3
  linear_combination hr

theorem publicBatchWrapper86_f6747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 19) = a (.wire 26 55) * a (.virt 5078) := by
  have c22635 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22636 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22637 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_4
  simp only [← c22635, ← c22636, ← c22637] at e_355_4
  have hr := e_355_4
  linear_combination hr

theorem publicBatchWrapper86_f6748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 23) = a (.wire 26 55) * a (.virt 5079) := by
  have c22638 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22639 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22640 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_5
  simp only [← c22638, ← c22639, ← c22640] at e_355_5
  have hr := e_355_5
  linear_combination hr

theorem publicBatchWrapper86_f6749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 27) = a (.wire 26 55) * a (.virt 5080) := by
  have c22641 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22642 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22643 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_6
  simp only [← c22641, ← c22642, ← c22643] at e_355_6
  have hr := e_355_6
  linear_combination hr

theorem publicBatchWrapper86_f6750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 31) = a (.wire 26 55) * a (.virt 5081) := by
  have c22644 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22645 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22646 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_7
  simp only [← c22644, ← c22645, ← c22646] at e_355_7
  have hr := e_355_7
  linear_combination hr

theorem publicBatchWrapper86_f6751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 35) = a (.wire 26 55) * a (.virt 5082) := by
  have c22647 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22648 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22649 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_8
  simp only [← c22647, ← c22648, ← c22649] at e_355_8
  have hr := e_355_8
  linear_combination hr

theorem publicBatchWrapper86_f6752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 39) = a (.wire 26 55) * a (.virt 5083) := by
  have c22650 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22651 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22652 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_9
  simp only [← c22650, ← c22651, ← c22652] at e_355_9
  have hr := e_355_9
  linear_combination hr

theorem publicBatchWrapper86_f6753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 43) = a (.wire 26 55) * a (.virt 5084) := by
  have c22653 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22654 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22655 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_355_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_10
  simp only [← c22653, ← c22654, ← c22655] at e_355_10
  have hr := e_355_10
  linear_combination hr

theorem publicBatchWrapper86_f6754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 47) = a (.wire 26 55) * a (.virt 5085) := by
  have c22656 := (publicBatchWrapper86_copies708 a h).1
  have c22657 := (publicBatchWrapper86_copies708 a h).2.1
  have c22658 := (publicBatchWrapper86_copies708 a h).2.2.1
  have e_355_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_11
  simp only [← c22656, ← c22657, ← c22658] at e_355_11
  have hr := e_355_11
  linear_combination hr

theorem publicBatchWrapper86_f6755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 51) = a (.wire 26 55) * a (.virt 5086) := by
  have c22659 := (publicBatchWrapper86_copies708 a h).2.2.2.1
  have c22660 := (publicBatchWrapper86_copies708 a h).2.2.2.2.1
  have c22661 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.1
  have e_355_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_12
  simp only [← c22659, ← c22660, ← c22661] at e_355_12
  have hr := e_355_12
  linear_combination hr

theorem publicBatchWrapper86_f6756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 55) = a (.wire 26 55) * a (.virt 5087) := by
  have c22662 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.1
  have c22663 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.1
  have c22664 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.1
  have e_355_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_13
  simp only [← c22662, ← c22663, ← c22664] at e_355_13
  have hr := e_355_13
  linear_combination hr

theorem publicBatchWrapper86_f6757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 59) = a (.wire 26 55) * a (.virt 5088) := by
  have c22665 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.1
  have c22666 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22667 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_14
  simp only [← c22665, ← c22666, ← c22667] at e_355_14
  have hr := e_355_14
  linear_combination hr

theorem publicBatchWrapper86_f6758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 63) = a (.wire 26 55) * a (.virt 5089) := by
  have c22668 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22669 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22670 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_15
  simp only [← c22668, ← c22669, ← c22670] at e_355_15
  have hr := e_355_15
  linear_combination hr

theorem publicBatchWrapper86_f6759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 67) = a (.wire 26 55) * a (.virt 5090) := by
  have c22671 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22672 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22673 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_16
  simp only [← c22671, ← c22672, ← c22673] at e_355_16
  have hr := e_355_16
  linear_combination hr

theorem publicBatchWrapper86_f6760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 71) = a (.wire 26 55) * a (.virt 5091) := by
  have c22674 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22675 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22676 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_17
  simp only [← c22674, ← c22675, ← c22676] at e_355_17
  have hr := e_355_17
  linear_combination hr

theorem publicBatchWrapper86_f6761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 75) = a (.wire 26 55) * a (.virt 5092) := by
  have c22677 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22678 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22679 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_18
  simp only [← c22677, ← c22678, ← c22679] at e_355_18
  have hr := e_355_18
  linear_combination hr

theorem publicBatchWrapper86_f6762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 79) = a (.wire 26 55) * a (.virt 5093) := by
  have c22680 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22681 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22682 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_19
  simp only [← c22680, ← c22681, ← c22682] at e_355_19
  have hr := e_355_19
  linear_combination hr

theorem publicBatchWrapper86_f6763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 3) = a (.wire 26 55) * a (.virt 5094) := by
  have c22683 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22684 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22685 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_0
  simp only [← c22683, ← c22684, ← c22685] at e_356_0
  have hr := e_356_0
  linear_combination hr

theorem publicBatchWrapper86_f6764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 7) = a (.wire 26 55) * a (.virt 5095) := by
  have c22686 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22687 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22688 := (publicBatchWrapper86_copies709 a h).1
  have e_356_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_1
  simp only [← c22686, ← c22687, ← c22688] at e_356_1
  have hr := e_356_1
  linear_combination hr

theorem publicBatchWrapper86_f6765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 11) = a (.wire 26 55) * a (.virt 5096) := by
  have c22689 := (publicBatchWrapper86_copies709 a h).2.1
  have c22690 := (publicBatchWrapper86_copies709 a h).2.2.1
  have c22691 := (publicBatchWrapper86_copies709 a h).2.2.2.1
  have e_356_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_2
  simp only [← c22689, ← c22690, ← c22691] at e_356_2
  have hr := e_356_2
  linear_combination hr

theorem publicBatchWrapper86_f6766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 15) = a (.wire 26 55) * a (.virt 5097) := by
  have c22692 := (publicBatchWrapper86_copies709 a h).2.2.2.2.1
  have c22693 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.1
  have c22694 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.1
  have e_356_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_3
  simp only [← c22692, ← c22693, ← c22694] at e_356_3
  have hr := e_356_3
  linear_combination hr

theorem publicBatchWrapper86_f6767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 19) = a (.wire 26 55) * a (.virt 5098) := by
  have c22695 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.1
  have c22696 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.1
  have c22697 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.1
  have e_356_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_4
  simp only [← c22695, ← c22696, ← c22697] at e_356_4
  have hr := e_356_4
  linear_combination hr

theorem publicBatchWrapper86_f6768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 23) = a (.wire 26 55) * a (.virt 5099) := by
  have c22698 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22699 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22700 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_5
  simp only [← c22698, ← c22699, ← c22700] at e_356_5
  have hr := e_356_5
  linear_combination hr

theorem publicBatchWrapper86_f6769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 27) = a (.wire 26 55) * a (.virt 5100) := by
  have c22701 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22702 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22703 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_6
  simp only [← c22701, ← c22702, ← c22703] at e_356_6
  have hr := e_356_6
  linear_combination hr

theorem publicBatchWrapper86_f6770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 31) = a (.wire 26 55) * a (.virt 5101) := by
  have c22704 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22705 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22706 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_7
  simp only [← c22704, ← c22705, ← c22706] at e_356_7
  have hr := e_356_7
  linear_combination hr

theorem publicBatchWrapper86_f6771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 35) = a (.wire 26 55) * a (.virt 5102) := by
  have c22707 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22708 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22709 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_8
  simp only [← c22707, ← c22708, ← c22709] at e_356_8
  have hr := e_356_8
  linear_combination hr

theorem publicBatchWrapper86_f6772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 39) = a (.wire 26 55) * a (.virt 5103) := by
  have c22710 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22711 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22712 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_9
  simp only [← c22710, ← c22711, ← c22712] at e_356_9
  have hr := e_356_9
  linear_combination hr

theorem publicBatchWrapper86_f6773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 43) = a (.wire 26 55) * a (.virt 5104) := by
  have c22713 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22714 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22715 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_10
  simp only [← c22713, ← c22714, ← c22715] at e_356_10
  have hr := e_356_10
  linear_combination hr

theorem publicBatchWrapper86_f6774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 47) = a (.wire 26 55) * a (.virt 5105) := by
  have c22716 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22717 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22718 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_11
  simp only [← c22716, ← c22717, ← c22718] at e_356_11
  have hr := e_356_11
  linear_combination hr

theorem publicBatchWrapper86_f6775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 51) = a (.wire 26 55) * a (.virt 5106) := by
  have c22719 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22720 := (publicBatchWrapper86_copies710 a h).1
  have c22721 := (publicBatchWrapper86_copies710 a h).2.1
  have e_356_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_12
  simp only [← c22719, ← c22720, ← c22721] at e_356_12
  have hr := e_356_12
  linear_combination hr

theorem publicBatchWrapper86_f6776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 55) = a (.wire 26 55) * a (.virt 5107) := by
  have c22722 := (publicBatchWrapper86_copies710 a h).2.2.1
  have c22723 := (publicBatchWrapper86_copies710 a h).2.2.2.1
  have c22724 := (publicBatchWrapper86_copies710 a h).2.2.2.2.1
  have e_356_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_13
  simp only [← c22722, ← c22723, ← c22724] at e_356_13
  have hr := e_356_13
  linear_combination hr

theorem publicBatchWrapper86_f6777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 59) = a (.wire 26 55) * a (.virt 5108) := by
  have c22725 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.1
  have c22726 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.1
  have c22727 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.1
  have e_356_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_14
  simp only [← c22725, ← c22726, ← c22727] at e_356_14
  have hr := e_356_14
  linear_combination hr

theorem publicBatchWrapper86_f6778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 63) = a (.wire 26 55) * a (.virt 5109) := by
  have c22728 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.1
  have c22729 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.1
  have c22730 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_356_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_15
  simp only [← c22728, ← c22729, ← c22730] at e_356_15
  have hr := e_356_15
  linear_combination hr

theorem publicBatchWrapper86_f6779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 67) = a (.wire 26 55) * a (.virt 5110) := by
  have c22731 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22732 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22733 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_16
  simp only [← c22731, ← c22732, ← c22733] at e_356_16
  have hr := e_356_16
  linear_combination hr

theorem publicBatchWrapper86_f6780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 71) = a (.wire 26 55) * a (.virt 5111) := by
  have c22734 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22735 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22736 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_17
  simp only [← c22734, ← c22735, ← c22736] at e_356_17
  have hr := e_356_17
  linear_combination hr

theorem publicBatchWrapper86_f6781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 75) = a (.wire 26 55) * a (.virt 5112) := by
  have c22737 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22738 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22739 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_18
  simp only [← c22737, ← c22738, ← c22739] at e_356_18
  have hr := e_356_18
  linear_combination hr

theorem publicBatchWrapper86_f6782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 79) = a (.wire 26 55) * a (.virt 5113) := by
  have c22740 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22741 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22742 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_19
  simp only [← c22740, ← c22741, ← c22742] at e_356_19
  have hr := e_356_19
  linear_combination hr

theorem publicBatchWrapper86_f6783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 3) = a (.wire 26 55) * a (.virt 5114) := by
  have c22743 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22744 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22745 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_0
  simp only [← c22743, ← c22744, ← c22745] at e_357_0
  have hr := e_357_0
  linear_combination hr

theorem publicBatchWrapper86_f6784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 7) = a (.wire 26 55) * a (.virt 5115) := by
  have c22746 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22747 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22748 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_1
  simp only [← c22746, ← c22747, ← c22748] at e_357_1
  have hr := e_357_1
  linear_combination hr

theorem publicBatchWrapper86_f6785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 11) = a (.wire 26 55) * a (.virt 5116) := by
  have c22749 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22750 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22751 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_357_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_2
  simp only [← c22749, ← c22750, ← c22751] at e_357_2
  have hr := e_357_2
  linear_combination hr

theorem publicBatchWrapper86_f6786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 15) = a (.wire 26 55) * a (.virt 5117) := by
  have c22752 := (publicBatchWrapper86_copies711 a h).1
  have c22753 := (publicBatchWrapper86_copies711 a h).2.1
  have c22754 := (publicBatchWrapper86_copies711 a h).2.2.1
  have e_357_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_3
  simp only [← c22752, ← c22753, ← c22754] at e_357_3
  have hr := e_357_3
  linear_combination hr

theorem publicBatchWrapper86_f6787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 19) = a (.wire 26 55) * a (.virt 5118) := by
  have c22755 := (publicBatchWrapper86_copies711 a h).2.2.2.1
  have c22756 := (publicBatchWrapper86_copies711 a h).2.2.2.2.1
  have c22757 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.1
  have e_357_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_4
  simp only [← c22755, ← c22756, ← c22757] at e_357_4
  have hr := e_357_4
  linear_combination hr

theorem publicBatchWrapper86_f6788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 23) = a (.wire 26 55) * a (.virt 5119) := by
  have c22758 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.1
  have c22759 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.1
  have c22760 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.1
  have e_357_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_5
  simp only [← c22758, ← c22759, ← c22760] at e_357_5
  have hr := e_357_5
  linear_combination hr

theorem publicBatchWrapper86_f6789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 27) = a (.wire 26 55) * a (.virt 5120) := by
  have c22761 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.1
  have c22762 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22763 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_6
  simp only [← c22761, ← c22762, ← c22763] at e_357_6
  have hr := e_357_6
  linear_combination hr

theorem publicBatchWrapper86_f6790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 31) = a (.wire 26 55) * a (.virt 5121) := by
  have c22764 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22765 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22766 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_7
  simp only [← c22764, ← c22765, ← c22766] at e_357_7
  have hr := e_357_7
  linear_combination hr

theorem publicBatchWrapper86_f6791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 35) = a (.wire 26 55) * a (.virt 5122) := by
  have c22767 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22768 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22769 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_8
  simp only [← c22767, ← c22768, ← c22769] at e_357_8
  have hr := e_357_8
  linear_combination hr

theorem publicBatchWrapper86_f6792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 39) = a (.wire 26 55) * a (.virt 5123) := by
  have c22770 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22771 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22772 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_9
  simp only [← c22770, ← c22771, ← c22772] at e_357_9
  have hr := e_357_9
  linear_combination hr

theorem publicBatchWrapper86_f6793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 43) = a (.wire 26 55) * a (.virt 5124) := by
  have c22773 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22774 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22775 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_10
  simp only [← c22773, ← c22774, ← c22775] at e_357_10
  have hr := e_357_10
  linear_combination hr

theorem publicBatchWrapper86_f6794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 47) = a (.wire 26 55) * a (.virt 5125) := by
  have c22776 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22777 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22778 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_11
  simp only [← c22776, ← c22777, ← c22778] at e_357_11
  have hr := e_357_11
  linear_combination hr

theorem publicBatchWrapper86_f6795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 51) = a (.wire 26 55) * a (.virt 5126) := by
  have c22779 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22780 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22781 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_12
  simp only [← c22779, ← c22780, ← c22781] at e_357_12
  have hr := e_357_12
  linear_combination hr

theorem publicBatchWrapper86_f6796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 55) = a (.wire 26 55) * a (.virt 5127) := by
  have c22782 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22783 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22784 := (publicBatchWrapper86_copies712 a h).1
  have e_357_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_13
  simp only [← c22782, ← c22783, ← c22784] at e_357_13
  have hr := e_357_13
  linear_combination hr

theorem publicBatchWrapper86_f6797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 59) = a (.wire 26 55) * a (.virt 5128) := by
  have c22785 := (publicBatchWrapper86_copies712 a h).2.1
  have c22786 := (publicBatchWrapper86_copies712 a h).2.2.1
  have c22787 := (publicBatchWrapper86_copies712 a h).2.2.2.1
  have e_357_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_14
  simp only [← c22785, ← c22786, ← c22787] at e_357_14
  have hr := e_357_14
  linear_combination hr

theorem publicBatchWrapper86_f6798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 63) = a (.wire 26 55) * a (.virt 5129) := by
  have c22788 := (publicBatchWrapper86_copies712 a h).2.2.2.2.1
  have c22789 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.1
  have c22790 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.1
  have e_357_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_15
  simp only [← c22788, ← c22789, ← c22790] at e_357_15
  have hr := e_357_15
  linear_combination hr

theorem publicBatchWrapper86_f6799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 67) = a (.wire 26 55) * a (.virt 5130) := by
  have c22791 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.1
  have c22792 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.1
  have c22793 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.1
  have e_357_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_16
  simp only [← c22791, ← c22792, ← c22793] at e_357_16
  have hr := e_357_16
  linear_combination hr

theorem publicBatchWrapper86_f6800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 71) = a (.wire 26 55) * a (.virt 5131) := by
  have c22794 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22795 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22796 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_17
  simp only [← c22794, ← c22795, ← c22796] at e_357_17
  have hr := e_357_17
  linear_combination hr

theorem publicBatchWrapper86_f6801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 75) = a (.wire 26 55) * a (.virt 5132) := by
  have c22797 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22798 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22799 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_18
  simp only [← c22797, ← c22798, ← c22799] at e_357_18
  have hr := e_357_18
  linear_combination hr

theorem publicBatchWrapper86_f6802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 79) = a (.wire 26 55) * a (.virt 5133) := by
  have c22800 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22801 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22802 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_19
  simp only [← c22800, ← c22801, ← c22802] at e_357_19
  have hr := e_357_19
  linear_combination hr

theorem publicBatchWrapper86_f6803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 3) = a (.wire 26 55) * a (.virt 5134) := by
  have c22803 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22804 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22805 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_0
  simp only [← c22803, ← c22804, ← c22805] at e_358_0
  have hr := e_358_0
  linear_combination hr

theorem publicBatchWrapper86_f6804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 7) = a (.wire 26 55) * a (.virt 5135) := by
  have c22806 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22807 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22808 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_1
  simp only [← c22806, ← c22807, ← c22808] at e_358_1
  have hr := e_358_1
  linear_combination hr

theorem publicBatchWrapper86_f6805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 11) = a (.wire 26 55) * a (.virt 5136) := by
  have c22809 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22810 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22811 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_2
  simp only [← c22809, ← c22810, ← c22811] at e_358_2
  have hr := e_358_2
  linear_combination hr

theorem publicBatchWrapper86_f6806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 15) = a (.wire 26 55) * a (.virt 5137) := by
  have c22812 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22813 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22814 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_3
  simp only [← c22812, ← c22813, ← c22814] at e_358_3
  have hr := e_358_3
  linear_combination hr

theorem publicBatchWrapper86_f6807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 19) = a (.wire 26 55) * a (.virt 5138) := by
  have c22815 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22816 := (publicBatchWrapper86_copies713 a h).1
  have c22817 := (publicBatchWrapper86_copies713 a h).2.1
  have e_358_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_4
  simp only [← c22815, ← c22816, ← c22817] at e_358_4
  have hr := e_358_4
  linear_combination hr

theorem publicBatchWrapper86_f6808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 23) = a (.wire 26 55) * a (.virt 5139) := by
  have c22818 := (publicBatchWrapper86_copies713 a h).2.2.1
  have c22819 := (publicBatchWrapper86_copies713 a h).2.2.2.1
  have c22820 := (publicBatchWrapper86_copies713 a h).2.2.2.2.1
  have e_358_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_5
  simp only [← c22818, ← c22819, ← c22820] at e_358_5
  have hr := e_358_5
  linear_combination hr

theorem publicBatchWrapper86_f6809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 27) = a (.wire 26 55) * a (.virt 5140) := by
  have c22821 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.1
  have c22822 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.1
  have c22823 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.1
  have e_358_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_6
  simp only [← c22821, ← c22822, ← c22823] at e_358_6
  have hr := e_358_6
  linear_combination hr

theorem publicBatchWrapper86_f6810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 31) = a (.wire 26 55) * a (.virt 5141) := by
  have c22824 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.1
  have c22825 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.1
  have c22826 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_358_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_7
  simp only [← c22824, ← c22825, ← c22826] at e_358_7
  have hr := e_358_7
  linear_combination hr

theorem publicBatchWrapper86_f6811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 35) = a (.wire 26 55) * a (.virt 5142) := by
  have c22827 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22828 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22829 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_8
  simp only [← c22827, ← c22828, ← c22829] at e_358_8
  have hr := e_358_8
  linear_combination hr

theorem publicBatchWrapper86_f6812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 39) = a (.wire 26 55) * a (.virt 5143) := by
  have c22830 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22831 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22832 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_9
  simp only [← c22830, ← c22831, ← c22832] at e_358_9
  have hr := e_358_9
  linear_combination hr

theorem publicBatchWrapper86_f6813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 43) = a (.wire 26 55) * a (.virt 5144) := by
  have c22833 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22834 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22835 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_10
  simp only [← c22833, ← c22834, ← c22835] at e_358_10
  have hr := e_358_10
  linear_combination hr

theorem publicBatchWrapper86_f6814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 47) = a (.wire 26 55) * a (.virt 5145) := by
  have c22836 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22837 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22838 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_11
  simp only [← c22836, ← c22837, ← c22838] at e_358_11
  have hr := e_358_11
  linear_combination hr

theorem publicBatchWrapper86_f6815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 51) = a (.wire 26 55) * a (.virt 5146) := by
  have c22839 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22840 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22841 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_12
  simp only [← c22839, ← c22840, ← c22841] at e_358_12
  have hr := e_358_12
  linear_combination hr

theorem publicBatchWrapper86_f6816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 55) = a (.wire 26 55) * a (.virt 5147) := by
  have c22842 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22843 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22844 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_13
  simp only [← c22842, ← c22843, ← c22844] at e_358_13
  have hr := e_358_13
  linear_combination hr

theorem publicBatchWrapper86_f6817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 59) = a (.wire 26 55) * a (.virt 5148) := by
  have c22845 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22846 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22847 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_358_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_14
  simp only [← c22845, ← c22846, ← c22847] at e_358_14
  have hr := e_358_14
  linear_combination hr

theorem publicBatchWrapper86_f6818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 63) = a (.wire 26 55) * a (.virt 5149) := by
  have c22848 := (publicBatchWrapper86_copies714 a h).1
  have c22849 := (publicBatchWrapper86_copies714 a h).2.1
  have c22850 := (publicBatchWrapper86_copies714 a h).2.2.1
  have e_358_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_15
  simp only [← c22848, ← c22849, ← c22850] at e_358_15
  have hr := e_358_15
  linear_combination hr

theorem publicBatchWrapper86_f6819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 67) = a (.wire 26 55) * a (.virt 5150) := by
  have c22851 := (publicBatchWrapper86_copies714 a h).2.2.2.1
  have c22852 := (publicBatchWrapper86_copies714 a h).2.2.2.2.1
  have c22853 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.1
  have e_358_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_16
  simp only [← c22851, ← c22852, ← c22853] at e_358_16
  have hr := e_358_16
  linear_combination hr

theorem publicBatchWrapper86_f6820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 71) = a (.wire 26 55) * a (.virt 5151) := by
  have c22854 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.1
  have c22855 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.1
  have c22856 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.1
  have e_358_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_17
  simp only [← c22854, ← c22855, ← c22856] at e_358_17
  have hr := e_358_17
  linear_combination hr

theorem publicBatchWrapper86_f6821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 75) = a (.wire 26 55) * a (.virt 5152) := by
  have c22857 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.1
  have c22858 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22859 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_18
  simp only [← c22857, ← c22858, ← c22859] at e_358_18
  have hr := e_358_18
  linear_combination hr

theorem publicBatchWrapper86_f6822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 79) = a (.wire 26 55) * a (.virt 5153) := by
  have c22860 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22861 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22862 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_19
  simp only [← c22860, ← c22861, ← c22862] at e_358_19
  have hr := e_358_19
  linear_combination hr

theorem publicBatchWrapper86_f6823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 3) = a (.wire 26 55) * a (.virt 5154) := by
  have c22863 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22864 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22865 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_0
  simp only [← c22863, ← c22864, ← c22865] at e_359_0
  have hr := e_359_0
  linear_combination hr

theorem publicBatchWrapper86_f6824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 7) = a (.wire 26 55) * a (.virt 5155) := by
  have c22866 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22867 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22868 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_1
  simp only [← c22866, ← c22867, ← c22868] at e_359_1
  have hr := e_359_1
  linear_combination hr

theorem publicBatchWrapper86_f6825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 11) = a (.wire 26 55) * a (.virt 5156) := by
  have c22869 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22870 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22871 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_2
  simp only [← c22869, ← c22870, ← c22871] at e_359_2
  have hr := e_359_2
  linear_combination hr

theorem publicBatchWrapper86_f6826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 15) = a (.wire 26 55) * a (.virt 5157) := by
  have c22872 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22873 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22874 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_3
  simp only [← c22872, ← c22873, ← c22874] at e_359_3
  have hr := e_359_3
  linear_combination hr

theorem publicBatchWrapper86_f6827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 19) = a (.wire 26 55) * a (.virt 5158) := by
  have c22875 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22876 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22877 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_4
  simp only [← c22875, ← c22876, ← c22877] at e_359_4
  have hr := e_359_4
  linear_combination hr

theorem publicBatchWrapper86_f6828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 23) = a (.wire 26 55) * a (.virt 5159) := by
  have c22878 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22879 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22880 := (publicBatchWrapper86_copies715 a h).1
  have e_359_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_5
  simp only [← c22878, ← c22879, ← c22880] at e_359_5
  have hr := e_359_5
  linear_combination hr

theorem publicBatchWrapper86_f6829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 27) = a (.wire 26 55) * a (.virt 5160) := by
  have c22881 := (publicBatchWrapper86_copies715 a h).2.1
  have c22882 := (publicBatchWrapper86_copies715 a h).2.2.1
  have c22883 := (publicBatchWrapper86_copies715 a h).2.2.2.1
  have e_359_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_6
  simp only [← c22881, ← c22882, ← c22883] at e_359_6
  have hr := e_359_6
  linear_combination hr

theorem publicBatchWrapper86_f6830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 31) = a (.wire 26 55) * a (.virt 5161) := by
  have c22884 := (publicBatchWrapper86_copies715 a h).2.2.2.2.1
  have c22885 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.1
  have c22886 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.1
  have e_359_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_7
  simp only [← c22884, ← c22885, ← c22886] at e_359_7
  have hr := e_359_7
  linear_combination hr

theorem publicBatchWrapper86_f6831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 35) = a (.wire 26 55) * a (.virt 5162) := by
  have c22887 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.1
  have c22888 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.1
  have c22889 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.1
  have e_359_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_8
  simp only [← c22887, ← c22888, ← c22889] at e_359_8
  have hr := e_359_8
  linear_combination hr

theorem publicBatchWrapper86_f6832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 39) = a (.wire 26 55) * a (.virt 5163) := by
  have c22890 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22891 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22892 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_9
  simp only [← c22890, ← c22891, ← c22892] at e_359_9
  have hr := e_359_9
  linear_combination hr

theorem publicBatchWrapper86_f6833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 43) = a (.wire 26 55) * a (.virt 5164) := by
  have c22893 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22894 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22895 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_10
  simp only [← c22893, ← c22894, ← c22895] at e_359_10
  have hr := e_359_10
  linear_combination hr

theorem publicBatchWrapper86_f6834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 47) = a (.wire 26 55) * a (.virt 5165) := by
  have c22896 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22897 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22898 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_11
  simp only [← c22896, ← c22897, ← c22898] at e_359_11
  have hr := e_359_11
  linear_combination hr

theorem publicBatchWrapper86_f6835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 51) = a (.wire 26 55) * a (.virt 5166) := by
  have c22899 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22900 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22901 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_12
  simp only [← c22899, ← c22900, ← c22901] at e_359_12
  have hr := e_359_12
  linear_combination hr

theorem publicBatchWrapper86_f6836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 55) = a (.wire 26 55) * a (.virt 5167) := by
  have c22902 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22903 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22904 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_13
  simp only [← c22902, ← c22903, ← c22904] at e_359_13
  have hr := e_359_13
  linear_combination hr

theorem publicBatchWrapper86_f6837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 59) = a (.wire 26 55) * a (.virt 5168) := by
  have c22905 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22906 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22907 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_14
  simp only [← c22905, ← c22906, ← c22907] at e_359_14
  have hr := e_359_14
  linear_combination hr

theorem publicBatchWrapper86_f6838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 63) = a (.wire 26 55) * a (.virt 5169) := by
  have c22908 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22909 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22910 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_15
  simp only [← c22908, ← c22909, ← c22910] at e_359_15
  have hr := e_359_15
  linear_combination hr

theorem publicBatchWrapper86_f6839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 67) = a (.wire 28 11) * a (.virt 5210) := by
  have c22911 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22912 := (publicBatchWrapper86_copies716 a h).1
  have c22913 := (publicBatchWrapper86_copies716 a h).2.1
  have e_359_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_16
  simp only [← c22911, ← c22912, ← c22913] at e_359_16
  have hr := e_359_16
  linear_combination hr

theorem publicBatchWrapper86_f6840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 71) = a (.wire 28 11) * a (.virt 5211) := by
  have c22914 := (publicBatchWrapper86_copies716 a h).2.2.1
  have c22915 := (publicBatchWrapper86_copies716 a h).2.2.2.1
  have c22916 := (publicBatchWrapper86_copies716 a h).2.2.2.2.1
  have e_359_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_17
  simp only [← c22914, ← c22915, ← c22916] at e_359_17
  have hr := e_359_17
  linear_combination hr

theorem publicBatchWrapper86_f6841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 75) = a (.wire 28 11) * a (.virt 5212) := by
  have c22917 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.1
  have c22918 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.1
  have c22919 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.1
  have e_359_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_18
  simp only [← c22917, ← c22918, ← c22919] at e_359_18
  have hr := e_359_18
  linear_combination hr

theorem publicBatchWrapper86_f6842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 79) = a (.wire 28 11) * a (.virt 5213) := by
  have c22920 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.1
  have c22921 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.1
  have c22922 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_359_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_19
  simp only [← c22920, ← c22921, ← c22922] at e_359_19
  have hr := e_359_19
  linear_combination hr

theorem publicBatchWrapper86_f6843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 3) = a (.wire 28 11) * a (.virt 5214) := by
  have c22923 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22924 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22925 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_0
  simp only [← c22923, ← c22924, ← c22925] at e_360_0
  have hr := e_360_0
  linear_combination hr

theorem publicBatchWrapper86_f6844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 7) = a (.wire 28 11) * a (.virt 5215) := by
  have c22926 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22927 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22928 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_1
  simp only [← c22926, ← c22927, ← c22928] at e_360_1
  have hr := e_360_1
  linear_combination hr

theorem publicBatchWrapper86_f6845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 11) = a (.wire 28 11) * a (.virt 5216) := by
  have c22929 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22930 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22931 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_2
  simp only [← c22929, ← c22930, ← c22931] at e_360_2
  have hr := e_360_2
  linear_combination hr

theorem publicBatchWrapper86_f6846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 15) = a (.wire 28 11) * a (.virt 5217) := by
  have c22932 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22933 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22934 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_3
  simp only [← c22932, ← c22933, ← c22934] at e_360_3
  have hr := e_360_3
  linear_combination hr

theorem publicBatchWrapper86_f6847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 19) = a (.wire 28 11) * a (.virt 5218) := by
  have c22935 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22936 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22937 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_4
  simp only [← c22935, ← c22936, ← c22937] at e_360_4
  have hr := e_360_4
  linear_combination hr

theorem publicBatchWrapper86_f6848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 23) = a (.wire 28 11) * a (.virt 5219) := by
  have c22938 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22939 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22940 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_5
  simp only [← c22938, ← c22939, ← c22940] at e_360_5
  have hr := e_360_5
  linear_combination hr

theorem publicBatchWrapper86_f6849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 27) = a (.wire 28 11) * a (.virt 5220) := by
  have c22941 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22942 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22943 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_360_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_6
  simp only [← c22941, ← c22942, ← c22943] at e_360_6
  have hr := e_360_6
  linear_combination hr

theorem publicBatchWrapper86_f6850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 31) = a (.wire 28 11) * a (.virt 5221) := by
  have c22944 := (publicBatchWrapper86_copies717 a h).1
  have c22945 := (publicBatchWrapper86_copies717 a h).2.1
  have c22946 := (publicBatchWrapper86_copies717 a h).2.2.1
  have e_360_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_7
  simp only [← c22944, ← c22945, ← c22946] at e_360_7
  have hr := e_360_7
  linear_combination hr

theorem publicBatchWrapper86_f6851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 35) = a (.wire 28 11) * a (.virt 5222) := by
  have c22947 := (publicBatchWrapper86_copies717 a h).2.2.2.1
  have c22948 := (publicBatchWrapper86_copies717 a h).2.2.2.2.1
  have c22949 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.1
  have e_360_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_8
  simp only [← c22947, ← c22948, ← c22949] at e_360_8
  have hr := e_360_8
  linear_combination hr

theorem publicBatchWrapper86_f6852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 39) = a (.wire 28 11) * a (.virt 5223) := by
  have c22950 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.1
  have c22951 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.1
  have c22952 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.1
  have e_360_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_9
  simp only [← c22950, ← c22951, ← c22952] at e_360_9
  have hr := e_360_9
  linear_combination hr

theorem publicBatchWrapper86_f6853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 43) = a (.wire 28 11) * a (.virt 5224) := by
  have c22953 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.1
  have c22954 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22955 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_10
  simp only [← c22953, ← c22954, ← c22955] at e_360_10
  have hr := e_360_10
  linear_combination hr

theorem publicBatchWrapper86_f6854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 47) = a (.wire 28 11) * a (.virt 5225) := by
  have c22956 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22957 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22958 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_11
  simp only [← c22956, ← c22957, ← c22958] at e_360_11
  have hr := e_360_11
  linear_combination hr

theorem publicBatchWrapper86_f6855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 51) = a (.wire 28 11) * a (.virt 5226) := by
  have c22959 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22960 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22961 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_12
  simp only [← c22959, ← c22960, ← c22961] at e_360_12
  have hr := e_360_12
  linear_combination hr

theorem publicBatchWrapper86_f6856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 55) = a (.wire 28 11) * a (.virt 5227) := by
  have c22962 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22963 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22964 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_13
  simp only [← c22962, ← c22963, ← c22964] at e_360_13
  have hr := e_360_13
  linear_combination hr

theorem publicBatchWrapper86_f6857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 59) = a (.wire 28 11) * a (.virt 5228) := by
  have c22965 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22966 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22967 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_14
  simp only [← c22965, ← c22966, ← c22967] at e_360_14
  have hr := e_360_14
  linear_combination hr

theorem publicBatchWrapper86_f6858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 63) = a (.wire 28 11) * a (.virt 5229) := by
  have c22968 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22969 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22970 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_15
  simp only [← c22968, ← c22969, ← c22970] at e_360_15
  have hr := e_360_15
  linear_combination hr

theorem publicBatchWrapper86_f6859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 67) = a (.wire 28 11) * a (.virt 5230) := by
  have c22971 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22972 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22973 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_16
  simp only [← c22971, ← c22972, ← c22973] at e_360_16
  have hr := e_360_16
  linear_combination hr

theorem publicBatchWrapper86_f6860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 71) = a (.wire 28 11) * a (.virt 5231) := by
  have c22974 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22975 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22976 := (publicBatchWrapper86_copies718 a h).1
  have e_360_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_17
  simp only [← c22974, ← c22975, ← c22976] at e_360_17
  have hr := e_360_17
  linear_combination hr

theorem publicBatchWrapper86_f6861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 75) = a (.wire 28 11) * a (.virt 5232) := by
  have c22977 := (publicBatchWrapper86_copies718 a h).2.1
  have c22978 := (publicBatchWrapper86_copies718 a h).2.2.1
  have c22979 := (publicBatchWrapper86_copies718 a h).2.2.2.1
  have e_360_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_18
  simp only [← c22977, ← c22978, ← c22979] at e_360_18
  have hr := e_360_18
  linear_combination hr

theorem publicBatchWrapper86_f6862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 79) = a (.wire 28 11) * a (.virt 5233) := by
  have c22980 := (publicBatchWrapper86_copies718 a h).2.2.2.2.1
  have c22981 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.1
  have c22982 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.1
  have e_360_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_19
  simp only [← c22980, ← c22981, ← c22982] at e_360_19
  have hr := e_360_19
  linear_combination hr

theorem publicBatchWrapper86_f6863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 3) = a (.wire 28 11) * a (.virt 5234) := by
  have c22983 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.1
  have c22984 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.1
  have c22985 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.1
  have e_361_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_0
  simp only [← c22983, ← c22984, ← c22985] at e_361_0
  have hr := e_361_0
  linear_combination hr

theorem publicBatchWrapper86_f6864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 7) = a (.wire 28 11) * a (.virt 5235) := by
  have c22986 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22987 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22988 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_1
  simp only [← c22986, ← c22987, ← c22988] at e_361_1
  have hr := e_361_1
  linear_combination hr

theorem publicBatchWrapper86_f6865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 11) = a (.wire 28 11) * a (.virt 5236) := by
  have c22989 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22990 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22991 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_2
  simp only [← c22989, ← c22990, ← c22991] at e_361_2
  have hr := e_361_2
  linear_combination hr

theorem publicBatchWrapper86_f6866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 15) = a (.wire 28 11) * a (.virt 5237) := by
  have c22992 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22993 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22994 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_3
  simp only [← c22992, ← c22993, ← c22994] at e_361_3
  have hr := e_361_3
  linear_combination hr

theorem publicBatchWrapper86_f6867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 19) = a (.wire 28 11) * a (.virt 5238) := by
  have c22995 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22996 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22997 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_4
  simp only [← c22995, ← c22996, ← c22997] at e_361_4
  have hr := e_361_4
  linear_combination hr

theorem publicBatchWrapper86_f6868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 23) = a (.wire 28 11) * a (.virt 5239) := by
  have c22998 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22999 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23000 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_5
  simp only [← c22998, ← c22999, ← c23000] at e_361_5
  have hr := e_361_5
  linear_combination hr

theorem publicBatchWrapper86_f6869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 27) = a (.wire 28 11) * a (.virt 5240) := by
  have c23001 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23002 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23003 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_6
  simp only [← c23001, ← c23002, ← c23003] at e_361_6
  have hr := e_361_6
  linear_combination hr

theorem publicBatchWrapper86_f6870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 31) = a (.wire 28 11) * a (.virt 5241) := by
  have c23004 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23005 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23006 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_7
  simp only [← c23004, ← c23005, ← c23006] at e_361_7
  have hr := e_361_7
  linear_combination hr

theorem publicBatchWrapper86_f6871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 35) = a (.wire 28 11) * a (.virt 5242) := by
  have c23007 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23008 := (publicBatchWrapper86_copies719 a h).1
  have c23009 := (publicBatchWrapper86_copies719 a h).2.1
  have e_361_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_8
  simp only [← c23007, ← c23008, ← c23009] at e_361_8
  have hr := e_361_8
  linear_combination hr

theorem publicBatchWrapper86_f6872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 39) = a (.wire 28 11) * a (.virt 5243) := by
  have c23010 := (publicBatchWrapper86_copies719 a h).2.2.1
  have c23011 := (publicBatchWrapper86_copies719 a h).2.2.2.1
  have c23012 := (publicBatchWrapper86_copies719 a h).2.2.2.2.1
  have e_361_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_9
  simp only [← c23010, ← c23011, ← c23012] at e_361_9
  have hr := e_361_9
  linear_combination hr

theorem publicBatchWrapper86_f6873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 43) = a (.wire 28 11) * a (.virt 5244) := by
  have c23013 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.1
  have c23014 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.1
  have c23015 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.1
  have e_361_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_10
  simp only [← c23013, ← c23014, ← c23015] at e_361_10
  have hr := e_361_10
  linear_combination hr

theorem publicBatchWrapper86_f6874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 47) = a (.wire 28 11) * a (.virt 5245) := by
  have c23016 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.1
  have c23017 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.1
  have c23018 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_361_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_11
  simp only [← c23016, ← c23017, ← c23018] at e_361_11
  have hr := e_361_11
  linear_combination hr

theorem publicBatchWrapper86_f6875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 51) = a (.wire 28 11) * a (.virt 5246) := by
  have c23019 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23020 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23021 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_12
  simp only [← c23019, ← c23020, ← c23021] at e_361_12
  have hr := e_361_12
  linear_combination hr

theorem publicBatchWrapper86_f6876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 55) = a (.wire 28 11) * a (.virt 5247) := by
  have c23022 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23023 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23024 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_13
  simp only [← c23022, ← c23023, ← c23024] at e_361_13
  have hr := e_361_13
  linear_combination hr

theorem publicBatchWrapper86_f6877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 59) = a (.wire 28 11) * a (.virt 5248) := by
  have c23025 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23026 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23027 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_14
  simp only [← c23025, ← c23026, ← c23027] at e_361_14
  have hr := e_361_14
  linear_combination hr

theorem publicBatchWrapper86_f6878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 63) = a (.wire 28 11) * a (.virt 5249) := by
  have c23028 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23029 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23030 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_15
  simp only [← c23028, ← c23029, ← c23030] at e_361_15
  have hr := e_361_15
  linear_combination hr

theorem publicBatchWrapper86_f6879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 67) = a (.wire 28 11) * a (.virt 5250) := by
  have c23031 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23032 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23033 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_16
  simp only [← c23031, ← c23032, ← c23033] at e_361_16
  have hr := e_361_16
  linear_combination hr

theorem publicBatchWrapper86_f6880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 71) = a (.wire 28 11) * a (.virt 5251) := by
  have c23034 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23035 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23036 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_17
  simp only [← c23034, ← c23035, ← c23036] at e_361_17
  have hr := e_361_17
  linear_combination hr

theorem publicBatchWrapper86_f6881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 75) = a (.wire 28 11) * a (.virt 5252) := by
  have c23037 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23038 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23039 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_361_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_18
  simp only [← c23037, ← c23038, ← c23039] at e_361_18
  have hr := e_361_18
  linear_combination hr

theorem publicBatchWrapper86_f6882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 79) = a (.wire 28 11) * a (.virt 5253) := by
  have c23040 := (publicBatchWrapper86_copies720 a h).1
  have c23041 := (publicBatchWrapper86_copies720 a h).2.1
  have c23042 := (publicBatchWrapper86_copies720 a h).2.2.1
  have e_361_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_19
  simp only [← c23040, ← c23041, ← c23042] at e_361_19
  have hr := e_361_19
  linear_combination hr

theorem publicBatchWrapper86_f6883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 3) = a (.wire 28 11) * a (.virt 5254) := by
  have c23043 := (publicBatchWrapper86_copies720 a h).2.2.2.1
  have c23044 := (publicBatchWrapper86_copies720 a h).2.2.2.2.1
  have c23045 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.1
  have e_362_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_0
  simp only [← c23043, ← c23044, ← c23045] at e_362_0
  have hr := e_362_0
  linear_combination hr

theorem publicBatchWrapper86_f6884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 7) = a (.wire 28 11) * a (.virt 5255) := by
  have c23046 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.1
  have c23047 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.1
  have c23048 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.1
  have e_362_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_1
  simp only [← c23046, ← c23047, ← c23048] at e_362_1
  have hr := e_362_1
  linear_combination hr

theorem publicBatchWrapper86_f6885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 11) = a (.wire 28 11) * a (.virt 5256) := by
  have c23049 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.1
  have c23050 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23051 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_2
  simp only [← c23049, ← c23050, ← c23051] at e_362_2
  have hr := e_362_2
  linear_combination hr

theorem publicBatchWrapper86_f6886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 15) = a (.wire 28 11) * a (.virt 5257) := by
  have c23052 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23053 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23054 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_3
  simp only [← c23052, ← c23053, ← c23054] at e_362_3
  have hr := e_362_3
  linear_combination hr

theorem publicBatchWrapper86_f6887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 19) = a (.wire 28 11) * a (.virt 5258) := by
  have c23055 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23056 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23057 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_4
  simp only [← c23055, ← c23056, ← c23057] at e_362_4
  have hr := e_362_4
  linear_combination hr

theorem publicBatchWrapper86_f6888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 23) = a (.wire 28 11) * a (.virt 5259) := by
  have c23058 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23059 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23060 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_5
  simp only [← c23058, ← c23059, ← c23060] at e_362_5
  have hr := e_362_5
  linear_combination hr

theorem publicBatchWrapper86_f6889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 27) = a (.wire 28 11) * a (.virt 5260) := by
  have c23061 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23062 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23063 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_6
  simp only [← c23061, ← c23062, ← c23063] at e_362_6
  have hr := e_362_6
  linear_combination hr

theorem publicBatchWrapper86_f6890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 31) = a (.wire 28 11) * a (.virt 5261) := by
  have c23064 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23065 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23066 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_7
  simp only [← c23064, ← c23065, ← c23066] at e_362_7
  have hr := e_362_7
  linear_combination hr

theorem publicBatchWrapper86_f6891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 35) = a (.wire 28 11) * a (.virt 5262) := by
  have c23067 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23068 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23069 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_8
  simp only [← c23067, ← c23068, ← c23069] at e_362_8
  have hr := e_362_8
  linear_combination hr

theorem publicBatchWrapper86_f6892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 39) = a (.wire 28 11) * a (.virt 5263) := by
  have c23070 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23071 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23072 := (publicBatchWrapper86_copies721 a h).1
  have e_362_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_9
  simp only [← c23070, ← c23071, ← c23072] at e_362_9
  have hr := e_362_9
  linear_combination hr

theorem publicBatchWrapper86_f6893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 43) = a (.wire 28 11) * a (.virt 5264) := by
  have c23073 := (publicBatchWrapper86_copies721 a h).2.1
  have c23074 := (publicBatchWrapper86_copies721 a h).2.2.1
  have c23075 := (publicBatchWrapper86_copies721 a h).2.2.2.1
  have e_362_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_10
  simp only [← c23073, ← c23074, ← c23075] at e_362_10
  have hr := e_362_10
  linear_combination hr

theorem publicBatchWrapper86_f6894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 47) = a (.wire 28 11) * a (.virt 5265) := by
  have c23076 := (publicBatchWrapper86_copies721 a h).2.2.2.2.1
  have c23077 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.1
  have c23078 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.1
  have e_362_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_11
  simp only [← c23076, ← c23077, ← c23078] at e_362_11
  have hr := e_362_11
  linear_combination hr

theorem publicBatchWrapper86_f6895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 51) = a (.wire 28 11) * a (.virt 5266) := by
  have c23079 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.1
  have c23080 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.1
  have c23081 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.1
  have e_362_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_12
  simp only [← c23079, ← c23080, ← c23081] at e_362_12
  have hr := e_362_12
  linear_combination hr

theorem publicBatchWrapper86_f6896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 55) = a (.wire 28 11) * a (.virt 5267) := by
  have c23082 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23083 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23084 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_13
  simp only [← c23082, ← c23083, ← c23084] at e_362_13
  have hr := e_362_13
  linear_combination hr

theorem publicBatchWrapper86_f6897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 59) = a (.wire 28 11) * a (.virt 5268) := by
  have c23085 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23086 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23087 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_14
  simp only [← c23085, ← c23086, ← c23087] at e_362_14
  have hr := e_362_14
  linear_combination hr

theorem publicBatchWrapper86_f6898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 63) = a (.wire 28 11) * a (.virt 5269) := by
  have c23088 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23089 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23090 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_15
  simp only [← c23088, ← c23089, ← c23090] at e_362_15
  have hr := e_362_15
  linear_combination hr

theorem publicBatchWrapper86_f6899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 67) = a (.wire 28 11) * a (.virt 5270) := by
  have c23091 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23092 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23093 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_16
  simp only [← c23091, ← c23092, ← c23093] at e_362_16
  have hr := e_362_16
  linear_combination hr

theorem publicBatchWrapper86_f6900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 71) = a (.wire 28 11) * a (.virt 5271) := by
  have c23094 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23095 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23096 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_17
  simp only [← c23094, ← c23095, ← c23096] at e_362_17
  have hr := e_362_17
  linear_combination hr

theorem publicBatchWrapper86_f6901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 75) = a (.wire 28 11) * a (.virt 5272) := by
  have c23097 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23098 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23099 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_18
  simp only [← c23097, ← c23098, ← c23099] at e_362_18
  have hr := e_362_18
  linear_combination hr

theorem publicBatchWrapper86_f6902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 79) = a (.wire 28 11) * a (.virt 5273) := by
  have c23100 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23101 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23102 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_19
  simp only [← c23100, ← c23101, ← c23102] at e_362_19
  have hr := e_362_19
  linear_combination hr

theorem publicBatchWrapper86_f6903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 3) = a (.wire 28 11) * a (.virt 5274) := by
  have c23103 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23104 := (publicBatchWrapper86_copies722 a h).1
  have c23105 := (publicBatchWrapper86_copies722 a h).2.1
  have e_363_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_0
  simp only [← c23103, ← c23104, ← c23105] at e_363_0
  have hr := e_363_0
  linear_combination hr

theorem publicBatchWrapper86_f6904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 7) = a (.wire 28 11) * a (.virt 5275) := by
  have c23106 := (publicBatchWrapper86_copies722 a h).2.2.1
  have c23107 := (publicBatchWrapper86_copies722 a h).2.2.2.1
  have c23108 := (publicBatchWrapper86_copies722 a h).2.2.2.2.1
  have e_363_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_1
  simp only [← c23106, ← c23107, ← c23108] at e_363_1
  have hr := e_363_1
  linear_combination hr

theorem publicBatchWrapper86_f6905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 11) = a (.wire 28 11) * a (.virt 5276) := by
  have c23109 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.1
  have c23110 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.1
  have c23111 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.1
  have e_363_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_2
  simp only [← c23109, ← c23110, ← c23111] at e_363_2
  have hr := e_363_2
  linear_combination hr

theorem publicBatchWrapper86_f6906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 15) = a (.wire 28 11) * a (.virt 5277) := by
  have c23112 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.1
  have c23113 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.1
  have c23114 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_363_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_3
  simp only [← c23112, ← c23113, ← c23114] at e_363_3
  have hr := e_363_3
  linear_combination hr

theorem publicBatchWrapper86_f6907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 19) = a (.wire 28 11) * a (.virt 5278) := by
  have c23115 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23116 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23117 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_4
  simp only [← c23115, ← c23116, ← c23117] at e_363_4
  have hr := e_363_4
  linear_combination hr

theorem publicBatchWrapper86_f6908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 23) = a (.wire 28 11) * a (.virt 5279) := by
  have c23118 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23119 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23120 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_5
  simp only [← c23118, ← c23119, ← c23120] at e_363_5
  have hr := e_363_5
  linear_combination hr

theorem publicBatchWrapper86_f6909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 27) = a (.wire 28 11) * a (.virt 5280) := by
  have c23121 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23122 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23123 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_6
  simp only [← c23121, ← c23122, ← c23123] at e_363_6
  have hr := e_363_6
  linear_combination hr

theorem publicBatchWrapper86_f6910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 31) = a (.wire 28 11) * a (.virt 5281) := by
  have c23124 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23125 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23126 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_7
  simp only [← c23124, ← c23125, ← c23126] at e_363_7
  have hr := e_363_7
  linear_combination hr

theorem publicBatchWrapper86_f6911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 35) = a (.wire 28 11) * a (.virt 5282) := by
  have c23127 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23128 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23129 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_8
  simp only [← c23127, ← c23128, ← c23129] at e_363_8
  have hr := e_363_8
  linear_combination hr

theorem publicBatchWrapper86_f6912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 39) = a (.wire 28 11) * a (.virt 5283) := by
  have c23130 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23131 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23132 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_9
  simp only [← c23130, ← c23131, ← c23132] at e_363_9
  have hr := e_363_9
  linear_combination hr

theorem publicBatchWrapper86_f6913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 43) = a (.wire 28 11) * a (.virt 5284) := by
  have c23133 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23134 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23135 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_363_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_10
  simp only [← c23133, ← c23134, ← c23135] at e_363_10
  have hr := e_363_10
  linear_combination hr

theorem publicBatchWrapper86_f6914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 47) = a (.wire 28 11) * a (.virt 5285) := by
  have c23136 := (publicBatchWrapper86_copies723 a h).1
  have c23137 := (publicBatchWrapper86_copies723 a h).2.1
  have c23138 := (publicBatchWrapper86_copies723 a h).2.2.1
  have e_363_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_11
  simp only [← c23136, ← c23137, ← c23138] at e_363_11
  have hr := e_363_11
  linear_combination hr

theorem publicBatchWrapper86_f6915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 51) = a (.wire 28 11) * a (.virt 5286) := by
  have c23139 := (publicBatchWrapper86_copies723 a h).2.2.2.1
  have c23140 := (publicBatchWrapper86_copies723 a h).2.2.2.2.1
  have c23141 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.1
  have e_363_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_12
  simp only [← c23139, ← c23140, ← c23141] at e_363_12
  have hr := e_363_12
  linear_combination hr

theorem publicBatchWrapper86_f6916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 55) = a (.wire 28 11) * a (.virt 5287) := by
  have c23142 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.1
  have c23143 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.1
  have c23144 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.1
  have e_363_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_13
  simp only [← c23142, ← c23143, ← c23144] at e_363_13
  have hr := e_363_13
  linear_combination hr

theorem publicBatchWrapper86_f6917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 59) = a (.wire 28 11) * a (.virt 5288) := by
  have c23145 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.1
  have c23146 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23147 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_14
  simp only [← c23145, ← c23146, ← c23147] at e_363_14
  have hr := e_363_14
  linear_combination hr

theorem publicBatchWrapper86_f6918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 63) = a (.wire 28 11) * a (.virt 5289) := by
  have c23148 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23149 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23150 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_15
  simp only [← c23148, ← c23149, ← c23150] at e_363_15
  have hr := e_363_15
  linear_combination hr

theorem publicBatchWrapper86_f6919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 67) = a (.wire 28 11) * a (.virt 5290) := by
  have c23151 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23152 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23153 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_16
  simp only [← c23151, ← c23152, ← c23153] at e_363_16
  have hr := e_363_16
  linear_combination hr

theorem publicBatchWrapper86_f6920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 71) = a (.wire 28 11) * a (.virt 5291) := by
  have c23154 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23155 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23156 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_17
  simp only [← c23154, ← c23155, ← c23156] at e_363_17
  have hr := e_363_17
  linear_combination hr

theorem publicBatchWrapper86_f6921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 75) = a (.wire 28 11) * a (.virt 5292) := by
  have c23157 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23158 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23159 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_18
  simp only [← c23157, ← c23158, ← c23159] at e_363_18
  have hr := e_363_18
  linear_combination hr

theorem publicBatchWrapper86_f6922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 79) = a (.wire 28 11) * a (.virt 5293) := by
  have c23160 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23161 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23162 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_19
  simp only [← c23160, ← c23161, ← c23162] at e_363_19
  have hr := e_363_19
  linear_combination hr

theorem publicBatchWrapper86_f6923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 3) = a (.wire 28 11) * a (.virt 5294) := by
  have c23163 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23164 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23165 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_0
  simp only [← c23163, ← c23164, ← c23165] at e_364_0
  have hr := e_364_0
  linear_combination hr

theorem publicBatchWrapper86_f6924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 7) = a (.wire 28 11) * a (.virt 5295) := by
  have c23166 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23167 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23168 := (publicBatchWrapper86_copies724 a h).1
  have e_364_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_1
  simp only [← c23166, ← c23167, ← c23168] at e_364_1
  have hr := e_364_1
  linear_combination hr

theorem publicBatchWrapper86_f6925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 11) = a (.wire 28 11) * a (.virt 5296) := by
  have c23169 := (publicBatchWrapper86_copies724 a h).2.1
  have c23170 := (publicBatchWrapper86_copies724 a h).2.2.1
  have c23171 := (publicBatchWrapper86_copies724 a h).2.2.2.1
  have e_364_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_2
  simp only [← c23169, ← c23170, ← c23171] at e_364_2
  have hr := e_364_2
  linear_combination hr

theorem publicBatchWrapper86_f6926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 15) = a (.wire 28 11) * a (.virt 5297) := by
  have c23172 := (publicBatchWrapper86_copies724 a h).2.2.2.2.1
  have c23173 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.1
  have c23174 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.1
  have e_364_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_3
  simp only [← c23172, ← c23173, ← c23174] at e_364_3
  have hr := e_364_3
  linear_combination hr

theorem publicBatchWrapper86_f6927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 19) = a (.wire 28 11) * a (.virt 5298) := by
  have c23175 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.1
  have c23176 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.1
  have c23177 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.1
  have e_364_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_4
  simp only [← c23175, ← c23176, ← c23177] at e_364_4
  have hr := e_364_4
  linear_combination hr

theorem publicBatchWrapper86_f6928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 23) = a (.wire 28 11) * a (.virt 5299) := by
  have c23178 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23179 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23180 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_5
  simp only [← c23178, ← c23179, ← c23180] at e_364_5
  have hr := e_364_5
  linear_combination hr

theorem publicBatchWrapper86_f6929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 27) = a (.wire 28 11) * a (.virt 5300) := by
  have c23181 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23182 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23183 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_6
  simp only [← c23181, ← c23182, ← c23183] at e_364_6
  have hr := e_364_6
  linear_combination hr

theorem publicBatchWrapper86_f6930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 31) = a (.wire 28 11) * a (.virt 5301) := by
  have c23184 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23185 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23186 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_7
  simp only [← c23184, ← c23185, ← c23186] at e_364_7
  have hr := e_364_7
  linear_combination hr

theorem publicBatchWrapper86_f6931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 35) = a (.wire 28 11) * a (.virt 5302) := by
  have c23187 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23188 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23189 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_8
  simp only [← c23187, ← c23188, ← c23189] at e_364_8
  have hr := e_364_8
  linear_combination hr

theorem publicBatchWrapper86_f6932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 39) = a (.wire 28 11) * a (.virt 5303) := by
  have c23190 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23191 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23192 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_9
  simp only [← c23190, ← c23191, ← c23192] at e_364_9
  have hr := e_364_9
  linear_combination hr

theorem publicBatchWrapper86_f6933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 43) = a (.wire 28 11) * a (.virt 5304) := by
  have c23193 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23194 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23195 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_10
  simp only [← c23193, ← c23194, ← c23195] at e_364_10
  have hr := e_364_10
  linear_combination hr

theorem publicBatchWrapper86_f6934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 47) = a (.wire 28 11) * a (.virt 5305) := by
  have c23196 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23197 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23198 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_11
  simp only [← c23196, ← c23197, ← c23198] at e_364_11
  have hr := e_364_11
  linear_combination hr

theorem publicBatchWrapper86_f6935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 51) = a (.wire 28 11) * a (.virt 5306) := by
  have c23199 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23200 := (publicBatchWrapper86_copies725 a h).1
  have c23201 := (publicBatchWrapper86_copies725 a h).2.1
  have e_364_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_12
  simp only [← c23199, ← c23200, ← c23201] at e_364_12
  have hr := e_364_12
  linear_combination hr

theorem publicBatchWrapper86_f6936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 55) = a (.wire 28 11) * a (.virt 5307) := by
  have c23202 := (publicBatchWrapper86_copies725 a h).2.2.1
  have c23203 := (publicBatchWrapper86_copies725 a h).2.2.2.1
  have c23204 := (publicBatchWrapper86_copies725 a h).2.2.2.2.1
  have e_364_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_13
  simp only [← c23202, ← c23203, ← c23204] at e_364_13
  have hr := e_364_13
  linear_combination hr

theorem publicBatchWrapper86_f6937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 59) = a (.wire 28 11) * a (.virt 5308) := by
  have c23205 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.1
  have c23206 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.1
  have c23207 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.1
  have e_364_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_14
  simp only [← c23205, ← c23206, ← c23207] at e_364_14
  have hr := e_364_14
  linear_combination hr

theorem publicBatchWrapper86_f6938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 63) = a (.wire 28 11) * a (.virt 5309) := by
  have c23208 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.1
  have c23209 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.1
  have c23210 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_364_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_15
  simp only [← c23208, ← c23209, ← c23210] at e_364_15
  have hr := e_364_15
  linear_combination hr

theorem publicBatchWrapper86_f6939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 67) = a (.wire 28 11) * a (.virt 5310) := by
  have c23211 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23212 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23213 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_16
  simp only [← c23211, ← c23212, ← c23213] at e_364_16
  have hr := e_364_16
  linear_combination hr

theorem publicBatchWrapper86_f6940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 71) = a (.wire 28 11) * a (.virt 5311) := by
  have c23214 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23215 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23216 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_17
  simp only [← c23214, ← c23215, ← c23216] at e_364_17
  have hr := e_364_17
  linear_combination hr

theorem publicBatchWrapper86_f6941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 75) = a (.wire 28 11) * a (.virt 5312) := by
  have c23217 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23218 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23219 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_18
  simp only [← c23217, ← c23218, ← c23219] at e_364_18
  have hr := e_364_18
  linear_combination hr

theorem publicBatchWrapper86_f6942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 79) = a (.wire 28 11) * a (.virt 5313) := by
  have c23220 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23221 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23222 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_19
  simp only [← c23220, ← c23221, ← c23222] at e_364_19
  have hr := e_364_19
  linear_combination hr

theorem publicBatchWrapper86_f6943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 3) = a (.wire 28 11) * a (.virt 5314) := by
  have c23223 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23224 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23225 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_0
  simp only [← c23223, ← c23224, ← c23225] at e_365_0
  have hr := e_365_0
  linear_combination hr

theorem publicBatchWrapper86_f6944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 7) = a (.wire 28 11) * a (.virt 5315) := by
  have c23226 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23227 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23228 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_1
  simp only [← c23226, ← c23227, ← c23228] at e_365_1
  have hr := e_365_1
  linear_combination hr

theorem publicBatchWrapper86_f6945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 11) = a (.wire 28 11) * a (.virt 5316) := by
  have c23229 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23230 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23231 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_365_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_2
  simp only [← c23229, ← c23230, ← c23231] at e_365_2
  have hr := e_365_2
  linear_combination hr

theorem publicBatchWrapper86_f6946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 15) = a (.wire 28 11) * a (.virt 5317) := by
  have c23232 := (publicBatchWrapper86_copies726 a h).1
  have c23233 := (publicBatchWrapper86_copies726 a h).2.1
  have c23234 := (publicBatchWrapper86_copies726 a h).2.2.1
  have e_365_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_3
  simp only [← c23232, ← c23233, ← c23234] at e_365_3
  have hr := e_365_3
  linear_combination hr

theorem publicBatchWrapper86_f6947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 19) = a (.wire 28 11) * a (.virt 5318) := by
  have c23235 := (publicBatchWrapper86_copies726 a h).2.2.2.1
  have c23236 := (publicBatchWrapper86_copies726 a h).2.2.2.2.1
  have c23237 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.1
  have e_365_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_4
  simp only [← c23235, ← c23236, ← c23237] at e_365_4
  have hr := e_365_4
  linear_combination hr

theorem publicBatchWrapper86_f6948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 23) = a (.wire 28 11) * a (.virt 5319) := by
  have c23238 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.1
  have c23239 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.1
  have c23240 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.1
  have e_365_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_5
  simp only [← c23238, ← c23239, ← c23240] at e_365_5
  have hr := e_365_5
  linear_combination hr

theorem publicBatchWrapper86_f6949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 27) = a (.wire 28 11) * a (.virt 5320) := by
  have c23241 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.1
  have c23242 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23243 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_6
  simp only [← c23241, ← c23242, ← c23243] at e_365_6
  have hr := e_365_6
  linear_combination hr

theorem publicBatchWrapper86_f6950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 31) = a (.wire 28 11) * a (.virt 5321) := by
  have c23244 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23245 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23246 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_7
  simp only [← c23244, ← c23245, ← c23246] at e_365_7
  have hr := e_365_7
  linear_combination hr

theorem publicBatchWrapper86_f6951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 35) = a (.wire 28 11) * a (.virt 5322) := by
  have c23247 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23248 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23249 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_8
  simp only [← c23247, ← c23248, ← c23249] at e_365_8
  have hr := e_365_8
  linear_combination hr

theorem publicBatchWrapper86_f6952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 39) = a (.wire 28 11) * a (.virt 5323) := by
  have c23250 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23251 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23252 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_9
  simp only [← c23250, ← c23251, ← c23252] at e_365_9
  have hr := e_365_9
  linear_combination hr

theorem publicBatchWrapper86_f6953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 43) = a (.wire 28 11) * a (.virt 5324) := by
  have c23253 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23254 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23255 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_10
  simp only [← c23253, ← c23254, ← c23255] at e_365_10
  have hr := e_365_10
  linear_combination hr

theorem publicBatchWrapper86_f6954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 47) = a (.wire 28 11) * a (.virt 5325) := by
  have c23256 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23257 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23258 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_11
  simp only [← c23256, ← c23257, ← c23258] at e_365_11
  have hr := e_365_11
  linear_combination hr

theorem publicBatchWrapper86_f6955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 51) = a (.wire 28 11) * a (.virt 5326) := by
  have c23259 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23260 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23261 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_12
  simp only [← c23259, ← c23260, ← c23261] at e_365_12
  have hr := e_365_12
  linear_combination hr

theorem publicBatchWrapper86_f6956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 55) = a (.wire 28 11) * a (.virt 5327) := by
  have c23262 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23263 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23264 := (publicBatchWrapper86_copies727 a h).1
  have e_365_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_13
  simp only [← c23262, ← c23263, ← c23264] at e_365_13
  have hr := e_365_13
  linear_combination hr

theorem publicBatchWrapper86_f6957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 59) = a (.wire 28 11) * a (.virt 5328) := by
  have c23265 := (publicBatchWrapper86_copies727 a h).2.1
  have c23266 := (publicBatchWrapper86_copies727 a h).2.2.1
  have c23267 := (publicBatchWrapper86_copies727 a h).2.2.2.1
  have e_365_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_14
  simp only [← c23265, ← c23266, ← c23267] at e_365_14
  have hr := e_365_14
  linear_combination hr

theorem publicBatchWrapper86_f6958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 63) = a (.wire 28 11) * a (.virt 5329) := by
  have c23268 := (publicBatchWrapper86_copies727 a h).2.2.2.2.1
  have c23269 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.1
  have c23270 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.1
  have e_365_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_15
  simp only [← c23268, ← c23269, ← c23270] at e_365_15
  have hr := e_365_15
  linear_combination hr

theorem publicBatchWrapper86_f6959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 67) = a (.wire 28 11) * a (.virt 5330) := by
  have c23271 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.1
  have c23272 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.1
  have c23273 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.1
  have e_365_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_16
  simp only [← c23271, ← c23272, ← c23273] at e_365_16
  have hr := e_365_16
  linear_combination hr

theorem publicBatchWrapper86_f6960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 71) = a (.wire 28 11) * a (.virt 5331) := by
  have c23274 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23275 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23276 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_17
  simp only [← c23274, ← c23275, ← c23276] at e_365_17
  have hr := e_365_17
  linear_combination hr

theorem publicBatchWrapper86_f6961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 75) = a (.wire 28 11) * a (.virt 5332) := by
  have c23277 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23278 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23279 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_18
  simp only [← c23277, ← c23278, ← c23279] at e_365_18
  have hr := e_365_18
  linear_combination hr

theorem publicBatchWrapper86_f6962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 79) = a (.wire 28 11) * a (.virt 5333) := by
  have c23280 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23281 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23282 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_19
  simp only [← c23280, ← c23281, ← c23282] at e_365_19
  have hr := e_365_19
  linear_combination hr

theorem publicBatchWrapper86_f6963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 3) = a (.wire 28 11) * a (.virt 5334) := by
  have c23283 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23284 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23285 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_0
  simp only [← c23283, ← c23284, ← c23285] at e_366_0
  have hr := e_366_0
  linear_combination hr

theorem publicBatchWrapper86_f6964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 7) = a (.wire 28 11) * a (.virt 5335) := by
  have c23286 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23287 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23288 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_1
  simp only [← c23286, ← c23287, ← c23288] at e_366_1
  have hr := e_366_1
  linear_combination hr

theorem publicBatchWrapper86_f6965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 11) = a (.wire 28 11) * a (.virt 5336) := by
  have c23289 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23290 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23291 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_2
  simp only [← c23289, ← c23290, ← c23291] at e_366_2
  have hr := e_366_2
  linear_combination hr

theorem publicBatchWrapper86_f6966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 15) = a (.wire 28 11) * a (.virt 5337) := by
  have c23292 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23293 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23294 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_3
  simp only [← c23292, ← c23293, ← c23294] at e_366_3
  have hr := e_366_3
  linear_combination hr

theorem publicBatchWrapper86_f6967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 19) = a (.wire 28 11) * a (.virt 5338) := by
  have c23295 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23296 := (publicBatchWrapper86_copies728 a h).1
  have c23297 := (publicBatchWrapper86_copies728 a h).2.1
  have e_366_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_4
  simp only [← c23295, ← c23296, ← c23297] at e_366_4
  have hr := e_366_4
  linear_combination hr

theorem publicBatchWrapper86_f6968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 23) = a (.wire 28 11) * a (.virt 5339) := by
  have c23298 := (publicBatchWrapper86_copies728 a h).2.2.1
  have c23299 := (publicBatchWrapper86_copies728 a h).2.2.2.1
  have c23300 := (publicBatchWrapper86_copies728 a h).2.2.2.2.1
  have e_366_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_5
  simp only [← c23298, ← c23299, ← c23300] at e_366_5
  have hr := e_366_5
  linear_combination hr

theorem publicBatchWrapper86_f6969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 27) = a (.wire 28 11) * a (.virt 5340) := by
  have c23301 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.1
  have c23302 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.1
  have c23303 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.1
  have e_366_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_6
  simp only [← c23301, ← c23302, ← c23303] at e_366_6
  have hr := e_366_6
  linear_combination hr

theorem publicBatchWrapper86_f6970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 31) = a (.wire 28 11) * a (.virt 5341) := by
  have c23304 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.1
  have c23305 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.1
  have c23306 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_366_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_7
  simp only [← c23304, ← c23305, ← c23306] at e_366_7
  have hr := e_366_7
  linear_combination hr

theorem publicBatchWrapper86_f6971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 35) = a (.wire 28 11) * a (.virt 5342) := by
  have c23307 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23308 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23309 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_8
  simp only [← c23307, ← c23308, ← c23309] at e_366_8
  have hr := e_366_8
  linear_combination hr

theorem publicBatchWrapper86_f6972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 39) = a (.wire 28 11) * a (.virt 5343) := by
  have c23310 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23311 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23312 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_9
  simp only [← c23310, ← c23311, ← c23312] at e_366_9
  have hr := e_366_9
  linear_combination hr

theorem publicBatchWrapper86_f6973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 43) = a (.wire 28 11) * a (.virt 5344) := by
  have c23313 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23314 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23315 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_10
  simp only [← c23313, ← c23314, ← c23315] at e_366_10
  have hr := e_366_10
  linear_combination hr

theorem publicBatchWrapper86_f6974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 47) = a (.wire 28 11) * a (.virt 5345) := by
  have c23316 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23317 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23318 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_11
  simp only [← c23316, ← c23317, ← c23318] at e_366_11
  have hr := e_366_11
  linear_combination hr

theorem publicBatchWrapper86_f6975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 51) = a (.wire 28 11) * a (.virt 5346) := by
  have c23319 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23320 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23321 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_12
  simp only [← c23319, ← c23320, ← c23321] at e_366_12
  have hr := e_366_12
  linear_combination hr

theorem publicBatchWrapper86_f6976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 55) = a (.wire 28 11) * a (.virt 5347) := by
  have c23322 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23323 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23324 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_13
  simp only [← c23322, ← c23323, ← c23324] at e_366_13
  have hr := e_366_13
  linear_combination hr

theorem publicBatchWrapper86_f6977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 59) = a (.wire 28 11) * a (.virt 5348) := by
  have c23325 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23326 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23327 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_366_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_14
  simp only [← c23325, ← c23326, ← c23327] at e_366_14
  have hr := e_366_14
  linear_combination hr

theorem publicBatchWrapper86_f6978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 63) = a (.wire 28 11) * a (.virt 5349) := by
  have c23328 := (publicBatchWrapper86_copies729 a h).1
  have c23329 := (publicBatchWrapper86_copies729 a h).2.1
  have c23330 := (publicBatchWrapper86_copies729 a h).2.2.1
  have e_366_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_15
  simp only [← c23328, ← c23329, ← c23330] at e_366_15
  have hr := e_366_15
  linear_combination hr

theorem publicBatchWrapper86_f6979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 67) = a (.wire 28 11) * a (.virt 5350) := by
  have c23331 := (publicBatchWrapper86_copies729 a h).2.2.2.1
  have c23332 := (publicBatchWrapper86_copies729 a h).2.2.2.2.1
  have c23333 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.1
  have e_366_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_16
  simp only [← c23331, ← c23332, ← c23333] at e_366_16
  have hr := e_366_16
  linear_combination hr

theorem publicBatchWrapper86_f6980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 71) = a (.wire 28 11) * a (.virt 5351) := by
  have c23334 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.1
  have c23335 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.1
  have c23336 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.1
  have e_366_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_17
  simp only [← c23334, ← c23335, ← c23336] at e_366_17
  have hr := e_366_17
  linear_combination hr

theorem publicBatchWrapper86_f6981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 75) = a (.wire 28 11) * a (.virt 5352) := by
  have c23337 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.1
  have c23338 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23339 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_18
  simp only [← c23337, ← c23338, ← c23339] at e_366_18
  have hr := e_366_18
  linear_combination hr

theorem publicBatchWrapper86_f6982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 79) = a (.wire 28 11) * a (.virt 5353) := by
  have c23340 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23341 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23342 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_19
  simp only [← c23340, ← c23341, ← c23342] at e_366_19
  have hr := e_366_19
  linear_combination hr

theorem publicBatchWrapper86_f6983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 3) = a (.wire 28 11) * a (.virt 5354) := by
  have c23343 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23344 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23345 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_0
  simp only [← c23343, ← c23344, ← c23345] at e_367_0
  have hr := e_367_0
  linear_combination hr

theorem publicBatchWrapper86_f6984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 7) = a (.wire 28 11) * a (.virt 5355) := by
  have c23346 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23347 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23348 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_1
  simp only [← c23346, ← c23347, ← c23348] at e_367_1
  have hr := e_367_1
  linear_combination hr

theorem publicBatchWrapper86_f6985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 11) = a (.wire 28 11) * a (.virt 5356) := by
  have c23349 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23350 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23351 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_2
  simp only [← c23349, ← c23350, ← c23351] at e_367_2
  have hr := e_367_2
  linear_combination hr

theorem publicBatchWrapper86_f6986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 15) = a (.wire 28 11) * a (.virt 5357) := by
  have c23352 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23353 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23354 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_3
  simp only [← c23352, ← c23353, ← c23354] at e_367_3
  have hr := e_367_3
  linear_combination hr

theorem publicBatchWrapper86_f6987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 19) = a (.wire 28 11) * a (.virt 5358) := by
  have c23355 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23356 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23357 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_4
  simp only [← c23355, ← c23356, ← c23357] at e_367_4
  have hr := e_367_4
  linear_combination hr

theorem publicBatchWrapper86_f6988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 23) = a (.wire 28 11) * a (.virt 5359) := by
  have c23358 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23359 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23360 := (publicBatchWrapper86_copies730 a h).1
  have e_367_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_5
  simp only [← c23358, ← c23359, ← c23360] at e_367_5
  have hr := e_367_5
  linear_combination hr

theorem publicBatchWrapper86_f6989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 27) = a (.wire 28 11) * a (.virt 5360) := by
  have c23361 := (publicBatchWrapper86_copies730 a h).2.1
  have c23362 := (publicBatchWrapper86_copies730 a h).2.2.1
  have c23363 := (publicBatchWrapper86_copies730 a h).2.2.2.1
  have e_367_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_6
  simp only [← c23361, ← c23362, ← c23363] at e_367_6
  have hr := e_367_6
  linear_combination hr

theorem publicBatchWrapper86_f6990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 31) = a (.wire 28 11) * a (.virt 5361) := by
  have c23364 := (publicBatchWrapper86_copies730 a h).2.2.2.2.1
  have c23365 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.1
  have c23366 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.1
  have e_367_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_7
  simp only [← c23364, ← c23365, ← c23366] at e_367_7
  have hr := e_367_7
  linear_combination hr

theorem publicBatchWrapper86_f6991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 35) = a (.wire 28 11) * a (.virt 5362) := by
  have c23367 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.1
  have c23368 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.1
  have c23369 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.1
  have e_367_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_8
  simp only [← c23367, ← c23368, ← c23369] at e_367_8
  have hr := e_367_8
  linear_combination hr

theorem publicBatchWrapper86_f6992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 39) = a (.wire 28 11) * a (.virt 5363) := by
  have c23370 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23371 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23372 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_9
  simp only [← c23370, ← c23371, ← c23372] at e_367_9
  have hr := e_367_9
  linear_combination hr

theorem publicBatchWrapper86_f6993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 43) = a (.wire 28 11) * a (.virt 5364) := by
  have c23373 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23374 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23375 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_10
  simp only [← c23373, ← c23374, ← c23375] at e_367_10
  have hr := e_367_10
  linear_combination hr

theorem publicBatchWrapper86_f6994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 47) = a (.wire 28 11) * a (.virt 5365) := by
  have c23376 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23377 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23378 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_11
  simp only [← c23376, ← c23377, ← c23378] at e_367_11
  have hr := e_367_11
  linear_combination hr

theorem publicBatchWrapper86_f6995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 51) = a (.wire 28 11) * a (.virt 5366) := by
  have c23379 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23380 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23381 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_12
  simp only [← c23379, ← c23380, ← c23381] at e_367_12
  have hr := e_367_12
  linear_combination hr

theorem publicBatchWrapper86_f6996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 55) = a (.wire 28 11) * a (.virt 5367) := by
  have c23382 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23383 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23384 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_13
  simp only [← c23382, ← c23383, ← c23384] at e_367_13
  have hr := e_367_13
  linear_combination hr

theorem publicBatchWrapper86_f6997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 59) = a (.wire 28 11) * a (.virt 5368) := by
  have c23385 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23386 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23387 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_14
  simp only [← c23385, ← c23386, ← c23387] at e_367_14
  have hr := e_367_14
  linear_combination hr

theorem publicBatchWrapper86_f6998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 63) = a (.wire 28 11) * a (.virt 5369) := by
  have c23388 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23389 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23390 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_15
  simp only [← c23388, ← c23389, ← c23390] at e_367_15
  have hr := e_367_15
  linear_combination hr

theorem publicBatchWrapper86_f6999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 67) = a (.wire 28 47) * a (.virt 5410) := by
  have c23391 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23392 := (publicBatchWrapper86_copies731 a h).1
  have c23393 := (publicBatchWrapper86_copies731 a h).2.1
  have e_367_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_16
  simp only [← c23391, ← c23392, ← c23393] at e_367_16
  have hr := e_367_16
  linear_combination hr

theorem publicBatchWrapper86_f7000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 71) = a (.wire 28 47) * a (.virt 5411) := by
  have c23394 := (publicBatchWrapper86_copies731 a h).2.2.1
  have c23395 := (publicBatchWrapper86_copies731 a h).2.2.2.1
  have c23396 := (publicBatchWrapper86_copies731 a h).2.2.2.2.1
  have e_367_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_17
  simp only [← c23394, ← c23395, ← c23396] at e_367_17
  have hr := e_367_17
  linear_combination hr

theorem publicBatchWrapper86_f7001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 75) = a (.wire 28 47) * a (.virt 5412) := by
  have c23397 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.1
  have c23398 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.1
  have c23399 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.1
  have e_367_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_18
  simp only [← c23397, ← c23398, ← c23399] at e_367_18
  have hr := e_367_18
  linear_combination hr

theorem publicBatchWrapper86_f7002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 79) = a (.wire 28 47) * a (.virt 5413) := by
  have c23400 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.1
  have c23401 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.1
  have c23402 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_367_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_19
  simp only [← c23400, ← c23401, ← c23402] at e_367_19
  have hr := e_367_19
  linear_combination hr

theorem publicBatchWrapper86_f7003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 3) = a (.wire 28 47) * a (.virt 5414) := by
  have c23403 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23404 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23405 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_0
  simp only [← c23403, ← c23404, ← c23405] at e_368_0
  have hr := e_368_0
  linear_combination hr

theorem publicBatchWrapper86_f7004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 7) = a (.wire 28 47) * a (.virt 5415) := by
  have c23406 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23407 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23408 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_1
  simp only [← c23406, ← c23407, ← c23408] at e_368_1
  have hr := e_368_1
  linear_combination hr

theorem publicBatchWrapper86_f7005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 11) = a (.wire 28 47) * a (.virt 5416) := by
  have c23409 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23410 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23411 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_2
  simp only [← c23409, ← c23410, ← c23411] at e_368_2
  have hr := e_368_2
  linear_combination hr

theorem publicBatchWrapper86_f7006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 15) = a (.wire 28 47) * a (.virt 5417) := by
  have c23412 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23413 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23414 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_3
  simp only [← c23412, ← c23413, ← c23414] at e_368_3
  have hr := e_368_3
  linear_combination hr

theorem publicBatchWrapper86_f7007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 19) = a (.wire 28 47) * a (.virt 5418) := by
  have c23415 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23416 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23417 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_4
  simp only [← c23415, ← c23416, ← c23417] at e_368_4
  have hr := e_368_4
  linear_combination hr

theorem publicBatchWrapper86_f7008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 23) = a (.wire 28 47) * a (.virt 5419) := by
  have c23418 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23419 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23420 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_5
  simp only [← c23418, ← c23419, ← c23420] at e_368_5
  have hr := e_368_5
  linear_combination hr

theorem publicBatchWrapper86_f7009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 27) = a (.wire 28 47) * a (.virt 5420) := by
  have c23421 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23422 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23423 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_368_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_6
  simp only [← c23421, ← c23422, ← c23423] at e_368_6
  have hr := e_368_6
  linear_combination hr

theorem publicBatchWrapper86_f7010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 31) = a (.wire 28 47) * a (.virt 5421) := by
  have c23424 := (publicBatchWrapper86_copies732 a h).1
  have c23425 := (publicBatchWrapper86_copies732 a h).2.1
  have c23426 := (publicBatchWrapper86_copies732 a h).2.2.1
  have e_368_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_7
  simp only [← c23424, ← c23425, ← c23426] at e_368_7
  have hr := e_368_7
  linear_combination hr

theorem publicBatchWrapper86_f7011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 35) = a (.wire 28 47) * a (.virt 5422) := by
  have c23427 := (publicBatchWrapper86_copies732 a h).2.2.2.1
  have c23428 := (publicBatchWrapper86_copies732 a h).2.2.2.2.1
  have c23429 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.1
  have e_368_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_8
  simp only [← c23427, ← c23428, ← c23429] at e_368_8
  have hr := e_368_8
  linear_combination hr

theorem publicBatchWrapper86_f7012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 39) = a (.wire 28 47) * a (.virt 5423) := by
  have c23430 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.1
  have c23431 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.1
  have c23432 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.1
  have e_368_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_9
  simp only [← c23430, ← c23431, ← c23432] at e_368_9
  have hr := e_368_9
  linear_combination hr

theorem publicBatchWrapper86_f7013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 43) = a (.wire 28 47) * a (.virt 5424) := by
  have c23433 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.1
  have c23434 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23435 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_10
  simp only [← c23433, ← c23434, ← c23435] at e_368_10
  have hr := e_368_10
  linear_combination hr

theorem publicBatchWrapper86_f7014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 47) = a (.wire 28 47) * a (.virt 5425) := by
  have c23436 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23437 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23438 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_11
  simp only [← c23436, ← c23437, ← c23438] at e_368_11
  have hr := e_368_11
  linear_combination hr

theorem publicBatchWrapper86_f7015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 51) = a (.wire 28 47) * a (.virt 5426) := by
  have c23439 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23440 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23441 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_12
  simp only [← c23439, ← c23440, ← c23441] at e_368_12
  have hr := e_368_12
  linear_combination hr

theorem publicBatchWrapper86_f7016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 55) = a (.wire 28 47) * a (.virt 5427) := by
  have c23442 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23443 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23444 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_13
  simp only [← c23442, ← c23443, ← c23444] at e_368_13
  have hr := e_368_13
  linear_combination hr

theorem publicBatchWrapper86_f7017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 59) = a (.wire 28 47) * a (.virt 5428) := by
  have c23445 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23446 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23447 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_14
  simp only [← c23445, ← c23446, ← c23447] at e_368_14
  have hr := e_368_14
  linear_combination hr

theorem publicBatchWrapper86_f7018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 63) = a (.wire 28 47) * a (.virt 5429) := by
  have c23448 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23449 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23450 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_15
  simp only [← c23448, ← c23449, ← c23450] at e_368_15
  have hr := e_368_15
  linear_combination hr

theorem publicBatchWrapper86_f7019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 67) = a (.wire 28 47) * a (.virt 5430) := by
  have c23451 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23452 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23453 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_16
  simp only [← c23451, ← c23452, ← c23453] at e_368_16
  have hr := e_368_16
  linear_combination hr

theorem publicBatchWrapper86_f7020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 71) = a (.wire 28 47) * a (.virt 5431) := by
  have c23454 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23455 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23456 := (publicBatchWrapper86_copies733 a h).1
  have e_368_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_17
  simp only [← c23454, ← c23455, ← c23456] at e_368_17
  have hr := e_368_17
  linear_combination hr

theorem publicBatchWrapper86_f7021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 75) = a (.wire 28 47) * a (.virt 5432) := by
  have c23457 := (publicBatchWrapper86_copies733 a h).2.1
  have c23458 := (publicBatchWrapper86_copies733 a h).2.2.1
  have c23459 := (publicBatchWrapper86_copies733 a h).2.2.2.1
  have e_368_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_18
  simp only [← c23457, ← c23458, ← c23459] at e_368_18
  have hr := e_368_18
  linear_combination hr

theorem publicBatchWrapper86_f7022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 79) = a (.wire 28 47) * a (.virt 5433) := by
  have c23460 := (publicBatchWrapper86_copies733 a h).2.2.2.2.1
  have c23461 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.1
  have c23462 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.1
  have e_368_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_19
  simp only [← c23460, ← c23461, ← c23462] at e_368_19
  have hr := e_368_19
  linear_combination hr

theorem publicBatchWrapper86_f7023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 3) = a (.wire 28 47) * a (.virt 5434) := by
  have c23463 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.1
  have c23464 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.1
  have c23465 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.1
  have e_369_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_0
  simp only [← c23463, ← c23464, ← c23465] at e_369_0
  have hr := e_369_0
  linear_combination hr

theorem publicBatchWrapper86_f7024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 7) = a (.wire 28 47) * a (.virt 5435) := by
  have c23466 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23467 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23468 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_1
  simp only [← c23466, ← c23467, ← c23468] at e_369_1
  have hr := e_369_1
  linear_combination hr

theorem publicBatchWrapper86_f7025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 11) = a (.wire 28 47) * a (.virt 5436) := by
  have c23469 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23470 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23471 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_2
  simp only [← c23469, ← c23470, ← c23471] at e_369_2
  have hr := e_369_2
  linear_combination hr

theorem publicBatchWrapper86_f7026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 15) = a (.wire 28 47) * a (.virt 5437) := by
  have c23472 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23473 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23474 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_3
  simp only [← c23472, ← c23473, ← c23474] at e_369_3
  have hr := e_369_3
  linear_combination hr

theorem publicBatchWrapper86_f7027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 19) = a (.wire 28 47) * a (.virt 5438) := by
  have c23475 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23476 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23477 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_4
  simp only [← c23475, ← c23476, ← c23477] at e_369_4
  have hr := e_369_4
  linear_combination hr

theorem publicBatchWrapper86_f7028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 23) = a (.wire 28 47) * a (.virt 5439) := by
  have c23478 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23479 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23480 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_5
  simp only [← c23478, ← c23479, ← c23480] at e_369_5
  have hr := e_369_5
  linear_combination hr

theorem publicBatchWrapper86_f7029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 27) = a (.wire 28 47) * a (.virt 5440) := by
  have c23481 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23482 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23483 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_6
  simp only [← c23481, ← c23482, ← c23483] at e_369_6
  have hr := e_369_6
  linear_combination hr

theorem publicBatchWrapper86_f7030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 31) = a (.wire 28 47) * a (.virt 5441) := by
  have c23484 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23485 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23486 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_7
  simp only [← c23484, ← c23485, ← c23486] at e_369_7
  have hr := e_369_7
  linear_combination hr

theorem publicBatchWrapper86_f7031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 35) = a (.wire 28 47) * a (.virt 5442) := by
  have c23487 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23488 := (publicBatchWrapper86_copies734 a h).1
  have c23489 := (publicBatchWrapper86_copies734 a h).2.1
  have e_369_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_8
  simp only [← c23487, ← c23488, ← c23489] at e_369_8
  have hr := e_369_8
  linear_combination hr

theorem publicBatchWrapper86_f7032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 39) = a (.wire 28 47) * a (.virt 5443) := by
  have c23490 := (publicBatchWrapper86_copies734 a h).2.2.1
  have c23491 := (publicBatchWrapper86_copies734 a h).2.2.2.1
  have c23492 := (publicBatchWrapper86_copies734 a h).2.2.2.2.1
  have e_369_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_9
  simp only [← c23490, ← c23491, ← c23492] at e_369_9
  have hr := e_369_9
  linear_combination hr

theorem publicBatchWrapper86_f7033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 43) = a (.wire 28 47) * a (.virt 5444) := by
  have c23493 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.1
  have c23494 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.1
  have c23495 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.1
  have e_369_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_10
  simp only [← c23493, ← c23494, ← c23495] at e_369_10
  have hr := e_369_10
  linear_combination hr

theorem publicBatchWrapper86_f7034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 47) = a (.wire 28 47) * a (.virt 5445) := by
  have c23496 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.1
  have c23497 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.1
  have c23498 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_369_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_11
  simp only [← c23496, ← c23497, ← c23498] at e_369_11
  have hr := e_369_11
  linear_combination hr

theorem publicBatchWrapper86_f7035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 51) = a (.wire 28 47) * a (.virt 5446) := by
  have c23499 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23500 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23501 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_12
  simp only [← c23499, ← c23500, ← c23501] at e_369_12
  have hr := e_369_12
  linear_combination hr

theorem publicBatchWrapper86_f7036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 55) = a (.wire 28 47) * a (.virt 5447) := by
  have c23502 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23503 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23504 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_13
  simp only [← c23502, ← c23503, ← c23504] at e_369_13
  have hr := e_369_13
  linear_combination hr

theorem publicBatchWrapper86_f7037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 59) = a (.wire 28 47) * a (.virt 5448) := by
  have c23505 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23506 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23507 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_14
  simp only [← c23505, ← c23506, ← c23507] at e_369_14
  have hr := e_369_14
  linear_combination hr

theorem publicBatchWrapper86_f7038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 63) = a (.wire 28 47) * a (.virt 5449) := by
  have c23508 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23509 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23510 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_15
  simp only [← c23508, ← c23509, ← c23510] at e_369_15
  have hr := e_369_15
  linear_combination hr

theorem publicBatchWrapper86_f7039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 67) = a (.wire 28 47) * a (.virt 5450) := by
  have c23511 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23512 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23513 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_16
  simp only [← c23511, ← c23512, ← c23513] at e_369_16
  have hr := e_369_16
  linear_combination hr

theorem publicBatchWrapper86_f7040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 71) = a (.wire 28 47) * a (.virt 5451) := by
  have c23514 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23515 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23516 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_17
  simp only [← c23514, ← c23515, ← c23516] at e_369_17
  have hr := e_369_17
  linear_combination hr

theorem publicBatchWrapper86_f7041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 75) = a (.wire 28 47) * a (.virt 5452) := by
  have c23517 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23518 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23519 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_369_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_18
  simp only [← c23517, ← c23518, ← c23519] at e_369_18
  have hr := e_369_18
  linear_combination hr

theorem publicBatchWrapper86_f7042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 79) = a (.wire 28 47) * a (.virt 5453) := by
  have c23520 := (publicBatchWrapper86_copies735 a h).1
  have c23521 := (publicBatchWrapper86_copies735 a h).2.1
  have c23522 := (publicBatchWrapper86_copies735 a h).2.2.1
  have e_369_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_19
  simp only [← c23520, ← c23521, ← c23522] at e_369_19
  have hr := e_369_19
  linear_combination hr

theorem publicBatchWrapper86_f7043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 3) = a (.wire 28 47) * a (.virt 5454) := by
  have c23523 := (publicBatchWrapper86_copies735 a h).2.2.2.1
  have c23524 := (publicBatchWrapper86_copies735 a h).2.2.2.2.1
  have c23525 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.1
  have e_370_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_0
  simp only [← c23523, ← c23524, ← c23525] at e_370_0
  have hr := e_370_0
  linear_combination hr

theorem publicBatchWrapper86_f7044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 7) = a (.wire 28 47) * a (.virt 5455) := by
  have c23526 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.1
  have c23527 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.1
  have c23528 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.1
  have e_370_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_1
  simp only [← c23526, ← c23527, ← c23528] at e_370_1
  have hr := e_370_1
  linear_combination hr

theorem publicBatchWrapper86_f7045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 11) = a (.wire 28 47) * a (.virt 5456) := by
  have c23529 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.1
  have c23530 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23531 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_2
  simp only [← c23529, ← c23530, ← c23531] at e_370_2
  have hr := e_370_2
  linear_combination hr

theorem publicBatchWrapper86_f7046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 15) = a (.wire 28 47) * a (.virt 5457) := by
  have c23532 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23533 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23534 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_3
  simp only [← c23532, ← c23533, ← c23534] at e_370_3
  have hr := e_370_3
  linear_combination hr

theorem publicBatchWrapper86_f7047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 19) = a (.wire 28 47) * a (.virt 5458) := by
  have c23535 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23536 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23537 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_4
  simp only [← c23535, ← c23536, ← c23537] at e_370_4
  have hr := e_370_4
  linear_combination hr

theorem publicBatchWrapper86_f7048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 23) = a (.wire 28 47) * a (.virt 5459) := by
  have c23538 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23539 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23540 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_5
  simp only [← c23538, ← c23539, ← c23540] at e_370_5
  have hr := e_370_5
  linear_combination hr

theorem publicBatchWrapper86_f7049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 27) = a (.wire 28 47) * a (.virt 5460) := by
  have c23541 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23542 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23543 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_6
  simp only [← c23541, ← c23542, ← c23543] at e_370_6
  have hr := e_370_6
  linear_combination hr

theorem publicBatchWrapper86_f7050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 31) = a (.wire 28 47) * a (.virt 5461) := by
  have c23544 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23545 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23546 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_7
  simp only [← c23544, ← c23545, ← c23546] at e_370_7
  have hr := e_370_7
  linear_combination hr

theorem publicBatchWrapper86_f7051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 35) = a (.wire 28 47) * a (.virt 5462) := by
  have c23547 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23548 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23549 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_8
  simp only [← c23547, ← c23548, ← c23549] at e_370_8
  have hr := e_370_8
  linear_combination hr

theorem publicBatchWrapper86_f7052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 39) = a (.wire 28 47) * a (.virt 5463) := by
  have c23550 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23551 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23552 := (publicBatchWrapper86_copies736 a h).1
  have e_370_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_9
  simp only [← c23550, ← c23551, ← c23552] at e_370_9
  have hr := e_370_9
  linear_combination hr

theorem publicBatchWrapper86_f7053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 43) = a (.wire 28 47) * a (.virt 5464) := by
  have c23553 := (publicBatchWrapper86_copies736 a h).2.1
  have c23554 := (publicBatchWrapper86_copies736 a h).2.2.1
  have c23555 := (publicBatchWrapper86_copies736 a h).2.2.2.1
  have e_370_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_10
  simp only [← c23553, ← c23554, ← c23555] at e_370_10
  have hr := e_370_10
  linear_combination hr

theorem publicBatchWrapper86_f7054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 47) = a (.wire 28 47) * a (.virt 5465) := by
  have c23556 := (publicBatchWrapper86_copies736 a h).2.2.2.2.1
  have c23557 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.1
  have c23558 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.1
  have e_370_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_11
  simp only [← c23556, ← c23557, ← c23558] at e_370_11
  have hr := e_370_11
  linear_combination hr

theorem publicBatchWrapper86_f7055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 51) = a (.wire 28 47) * a (.virt 5466) := by
  have c23559 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.1
  have c23560 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.1
  have c23561 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.1
  have e_370_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_12
  simp only [← c23559, ← c23560, ← c23561] at e_370_12
  have hr := e_370_12
  linear_combination hr

theorem publicBatchWrapper86_f7056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 55) = a (.wire 28 47) * a (.virt 5467) := by
  have c23562 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23563 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23564 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_13
  simp only [← c23562, ← c23563, ← c23564] at e_370_13
  have hr := e_370_13
  linear_combination hr

theorem publicBatchWrapper86_f7057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 59) = a (.wire 28 47) * a (.virt 5468) := by
  have c23565 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23566 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23567 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_14
  simp only [← c23565, ← c23566, ← c23567] at e_370_14
  have hr := e_370_14
  linear_combination hr

theorem publicBatchWrapper86_f7058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 63) = a (.wire 28 47) * a (.virt 5469) := by
  have c23568 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23569 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23570 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_15
  simp only [← c23568, ← c23569, ← c23570] at e_370_15
  have hr := e_370_15
  linear_combination hr

theorem publicBatchWrapper86_f7059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 67) = a (.wire 28 47) * a (.virt 5470) := by
  have c23571 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23572 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23573 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_16
  simp only [← c23571, ← c23572, ← c23573] at e_370_16
  have hr := e_370_16
  linear_combination hr

theorem publicBatchWrapper86_f7060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 71) = a (.wire 28 47) * a (.virt 5471) := by
  have c23574 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23575 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23576 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_17
  simp only [← c23574, ← c23575, ← c23576] at e_370_17
  have hr := e_370_17
  linear_combination hr

theorem publicBatchWrapper86_f7061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 75) = a (.wire 28 47) * a (.virt 5472) := by
  have c23577 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23578 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23579 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_18
  simp only [← c23577, ← c23578, ← c23579] at e_370_18
  have hr := e_370_18
  linear_combination hr

theorem publicBatchWrapper86_f7062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 79) = a (.wire 28 47) * a (.virt 5473) := by
  have c23580 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23581 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23582 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_19
  simp only [← c23580, ← c23581, ← c23582] at e_370_19
  have hr := e_370_19
  linear_combination hr

theorem publicBatchWrapper86_f7063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 3) = a (.wire 28 47) * a (.virt 5474) := by
  have c23583 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23584 := (publicBatchWrapper86_copies737 a h).1
  have c23585 := (publicBatchWrapper86_copies737 a h).2.1
  have e_371_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_0
  simp only [← c23583, ← c23584, ← c23585] at e_371_0
  have hr := e_371_0
  linear_combination hr

theorem publicBatchWrapper86_f7064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 7) = a (.wire 28 47) * a (.virt 5475) := by
  have c23586 := (publicBatchWrapper86_copies737 a h).2.2.1
  have c23587 := (publicBatchWrapper86_copies737 a h).2.2.2.1
  have c23588 := (publicBatchWrapper86_copies737 a h).2.2.2.2.1
  have e_371_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_1
  simp only [← c23586, ← c23587, ← c23588] at e_371_1
  have hr := e_371_1
  linear_combination hr

theorem publicBatchWrapper86_f7065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 11) = a (.wire 28 47) * a (.virt 5476) := by
  have c23589 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.1
  have c23590 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.1
  have c23591 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.1
  have e_371_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_2
  simp only [← c23589, ← c23590, ← c23591] at e_371_2
  have hr := e_371_2
  linear_combination hr

theorem publicBatchWrapper86_f7066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 15) = a (.wire 28 47) * a (.virt 5477) := by
  have c23592 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.1
  have c23593 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.1
  have c23594 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_371_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_3
  simp only [← c23592, ← c23593, ← c23594] at e_371_3
  have hr := e_371_3
  linear_combination hr

theorem publicBatchWrapper86_f7067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 19) = a (.wire 28 47) * a (.virt 5478) := by
  have c23595 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23596 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23597 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_4
  simp only [← c23595, ← c23596, ← c23597] at e_371_4
  have hr := e_371_4
  linear_combination hr

theorem publicBatchWrapper86_f7068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 23) = a (.wire 28 47) * a (.virt 5479) := by
  have c23598 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23599 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23600 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_5
  simp only [← c23598, ← c23599, ← c23600] at e_371_5
  have hr := e_371_5
  linear_combination hr

theorem publicBatchWrapper86_f7069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 27) = a (.wire 28 47) * a (.virt 5480) := by
  have c23601 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23602 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23603 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_6
  simp only [← c23601, ← c23602, ← c23603] at e_371_6
  have hr := e_371_6
  linear_combination hr

theorem publicBatchWrapper86_f7070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 31) = a (.wire 28 47) * a (.virt 5481) := by
  have c23604 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23605 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23606 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_7
  simp only [← c23604, ← c23605, ← c23606] at e_371_7
  have hr := e_371_7
  linear_combination hr

theorem publicBatchWrapper86_f7071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 35) = a (.wire 28 47) * a (.virt 5482) := by
  have c23607 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23608 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23609 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_8
  simp only [← c23607, ← c23608, ← c23609] at e_371_8
  have hr := e_371_8
  linear_combination hr

theorem publicBatchWrapper86_f7072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 39) = a (.wire 28 47) * a (.virt 5483) := by
  have c23610 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23611 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23612 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_9
  simp only [← c23610, ← c23611, ← c23612] at e_371_9
  have hr := e_371_9
  linear_combination hr

theorem publicBatchWrapper86_f7073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 43) = a (.wire 28 47) * a (.virt 5484) := by
  have c23613 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23614 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23615 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_371_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_10
  simp only [← c23613, ← c23614, ← c23615] at e_371_10
  have hr := e_371_10
  linear_combination hr

theorem publicBatchWrapper86_f7074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 47) = a (.wire 28 47) * a (.virt 5485) := by
  have c23616 := (publicBatchWrapper86_copies738 a h).1
  have c23617 := (publicBatchWrapper86_copies738 a h).2.1
  have c23618 := (publicBatchWrapper86_copies738 a h).2.2.1
  have e_371_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_11
  simp only [← c23616, ← c23617, ← c23618] at e_371_11
  have hr := e_371_11
  linear_combination hr

theorem publicBatchWrapper86_f7075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 51) = a (.wire 28 47) * a (.virt 5486) := by
  have c23619 := (publicBatchWrapper86_copies738 a h).2.2.2.1
  have c23620 := (publicBatchWrapper86_copies738 a h).2.2.2.2.1
  have c23621 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.1
  have e_371_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_12
  simp only [← c23619, ← c23620, ← c23621] at e_371_12
  have hr := e_371_12
  linear_combination hr

theorem publicBatchWrapper86_f7076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 55) = a (.wire 28 47) * a (.virt 5487) := by
  have c23622 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.1
  have c23623 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.1
  have c23624 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.1
  have e_371_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_13
  simp only [← c23622, ← c23623, ← c23624] at e_371_13
  have hr := e_371_13
  linear_combination hr

theorem publicBatchWrapper86_f7077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 59) = a (.wire 28 47) * a (.virt 5488) := by
  have c23625 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.1
  have c23626 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23627 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_14
  simp only [← c23625, ← c23626, ← c23627] at e_371_14
  have hr := e_371_14
  linear_combination hr

theorem publicBatchWrapper86_f7078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 63) = a (.wire 28 47) * a (.virt 5489) := by
  have c23628 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23629 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23630 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_15
  simp only [← c23628, ← c23629, ← c23630] at e_371_15
  have hr := e_371_15
  linear_combination hr

theorem publicBatchWrapper86_f7079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 67) = a (.wire 28 47) * a (.virt 5490) := by
  have c23631 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23632 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23633 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_16
  simp only [← c23631, ← c23632, ← c23633] at e_371_16
  have hr := e_371_16
  linear_combination hr

theorem publicBatchWrapper86_f7080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 71) = a (.wire 28 47) * a (.virt 5491) := by
  have c23634 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23635 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23636 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_17
  simp only [← c23634, ← c23635, ← c23636] at e_371_17
  have hr := e_371_17
  linear_combination hr

theorem publicBatchWrapper86_f7081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 75) = a (.wire 28 47) * a (.virt 5492) := by
  have c23637 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23638 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23639 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_18
  simp only [← c23637, ← c23638, ← c23639] at e_371_18
  have hr := e_371_18
  linear_combination hr

theorem publicBatchWrapper86_f7082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 79) = a (.wire 28 47) * a (.virt 5493) := by
  have c23640 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23641 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23642 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_19
  simp only [← c23640, ← c23641, ← c23642] at e_371_19
  have hr := e_371_19
  linear_combination hr

theorem publicBatchWrapper86_f7083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 3) = a (.wire 28 47) * a (.virt 5494) := by
  have c23643 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23644 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23645 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_0
  simp only [← c23643, ← c23644, ← c23645] at e_372_0
  have hr := e_372_0
  linear_combination hr

theorem publicBatchWrapper86_f7084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 7) = a (.wire 28 47) * a (.virt 5495) := by
  have c23646 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23647 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23648 := (publicBatchWrapper86_copies739 a h).1
  have e_372_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_1
  simp only [← c23646, ← c23647, ← c23648] at e_372_1
  have hr := e_372_1
  linear_combination hr

theorem publicBatchWrapper86_f7085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 11) = a (.wire 28 47) * a (.virt 5496) := by
  have c23649 := (publicBatchWrapper86_copies739 a h).2.1
  have c23650 := (publicBatchWrapper86_copies739 a h).2.2.1
  have c23651 := (publicBatchWrapper86_copies739 a h).2.2.2.1
  have e_372_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_2
  simp only [← c23649, ← c23650, ← c23651] at e_372_2
  have hr := e_372_2
  linear_combination hr

theorem publicBatchWrapper86_f7086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 15) = a (.wire 28 47) * a (.virt 5497) := by
  have c23652 := (publicBatchWrapper86_copies739 a h).2.2.2.2.1
  have c23653 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.1
  have c23654 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.1
  have e_372_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_3
  simp only [← c23652, ← c23653, ← c23654] at e_372_3
  have hr := e_372_3
  linear_combination hr

theorem publicBatchWrapper86_f7087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 19) = a (.wire 28 47) * a (.virt 5498) := by
  have c23655 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.1
  have c23656 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.1
  have c23657 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.1
  have e_372_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_4
  simp only [← c23655, ← c23656, ← c23657] at e_372_4
  have hr := e_372_4
  linear_combination hr

theorem publicBatchWrapper86_f7088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 23) = a (.wire 28 47) * a (.virt 5499) := by
  have c23658 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23659 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23660 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_5
  simp only [← c23658, ← c23659, ← c23660] at e_372_5
  have hr := e_372_5
  linear_combination hr

theorem publicBatchWrapper86_f7089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 27) = a (.wire 28 47) * a (.virt 5500) := by
  have c23661 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23662 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23663 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_6
  simp only [← c23661, ← c23662, ← c23663] at e_372_6
  have hr := e_372_6
  linear_combination hr

theorem publicBatchWrapper86_f7090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 31) = a (.wire 28 47) * a (.virt 5501) := by
  have c23664 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23665 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23666 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_7
  simp only [← c23664, ← c23665, ← c23666] at e_372_7
  have hr := e_372_7
  linear_combination hr

theorem publicBatchWrapper86_f7091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 35) = a (.wire 28 47) * a (.virt 5502) := by
  have c23667 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23668 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23669 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_8
  simp only [← c23667, ← c23668, ← c23669] at e_372_8
  have hr := e_372_8
  linear_combination hr

theorem publicBatchWrapper86_f7092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 39) = a (.wire 28 47) * a (.virt 5503) := by
  have c23670 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23671 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23672 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_9
  simp only [← c23670, ← c23671, ← c23672] at e_372_9
  have hr := e_372_9
  linear_combination hr

theorem publicBatchWrapper86_f7093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 43) = a (.wire 28 47) * a (.virt 5504) := by
  have c23673 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23674 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23675 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_10
  simp only [← c23673, ← c23674, ← c23675] at e_372_10
  have hr := e_372_10
  linear_combination hr

theorem publicBatchWrapper86_f7094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 47) = a (.wire 28 47) * a (.virt 5505) := by
  have c23676 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23677 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23678 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_11
  simp only [← c23676, ← c23677, ← c23678] at e_372_11
  have hr := e_372_11
  linear_combination hr

theorem publicBatchWrapper86_f7095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 51) = a (.wire 28 47) * a (.virt 5506) := by
  have c23679 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23680 := (publicBatchWrapper86_copies740 a h).1
  have c23681 := (publicBatchWrapper86_copies740 a h).2.1
  have e_372_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_12
  simp only [← c23679, ← c23680, ← c23681] at e_372_12
  have hr := e_372_12
  linear_combination hr

theorem publicBatchWrapper86_f7096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 55) = a (.wire 28 47) * a (.virt 5507) := by
  have c23682 := (publicBatchWrapper86_copies740 a h).2.2.1
  have c23683 := (publicBatchWrapper86_copies740 a h).2.2.2.1
  have c23684 := (publicBatchWrapper86_copies740 a h).2.2.2.2.1
  have e_372_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_13
  simp only [← c23682, ← c23683, ← c23684] at e_372_13
  have hr := e_372_13
  linear_combination hr

theorem publicBatchWrapper86_f7097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 59) = a (.wire 28 47) * a (.virt 5508) := by
  have c23685 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.1
  have c23686 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.1
  have c23687 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.1
  have e_372_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_14
  simp only [← c23685, ← c23686, ← c23687] at e_372_14
  have hr := e_372_14
  linear_combination hr

theorem publicBatchWrapper86_f7098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 63) = a (.wire 28 47) * a (.virt 5509) := by
  have c23688 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.1
  have c23689 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.1
  have c23690 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_372_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_15
  simp only [← c23688, ← c23689, ← c23690] at e_372_15
  have hr := e_372_15
  linear_combination hr

theorem publicBatchWrapper86_f7099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 67) = a (.wire 28 47) * a (.virt 5510) := by
  have c23691 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23692 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23693 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_16
  simp only [← c23691, ← c23692, ← c23693] at e_372_16
  have hr := e_372_16
  linear_combination hr

theorem publicBatchWrapper86_f7100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 71) = a (.wire 28 47) * a (.virt 5511) := by
  have c23694 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23695 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23696 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_17
  simp only [← c23694, ← c23695, ← c23696] at e_372_17
  have hr := e_372_17
  linear_combination hr

theorem publicBatchWrapper86_f7101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 75) = a (.wire 28 47) * a (.virt 5512) := by
  have c23697 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23698 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23699 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_18
  simp only [← c23697, ← c23698, ← c23699] at e_372_18
  have hr := e_372_18
  linear_combination hr

theorem publicBatchWrapper86_f7102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 79) = a (.wire 28 47) * a (.virt 5513) := by
  have c23700 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23701 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23702 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_19
  simp only [← c23700, ← c23701, ← c23702] at e_372_19
  have hr := e_372_19
  linear_combination hr

theorem publicBatchWrapper86_f7103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 3) = a (.wire 28 47) * a (.virt 5514) := by
  have c23703 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23704 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23705 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_0
  simp only [← c23703, ← c23704, ← c23705] at e_373_0
  have hr := e_373_0
  linear_combination hr

theorem publicBatchWrapper86_f7104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 7) = a (.wire 28 47) * a (.virt 5515) := by
  have c23706 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23707 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23708 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_1
  simp only [← c23706, ← c23707, ← c23708] at e_373_1
  have hr := e_373_1
  linear_combination hr

theorem publicBatchWrapper86_f7105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 11) = a (.wire 28 47) * a (.virt 5516) := by
  have c23709 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23710 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23711 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_373_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_2
  simp only [← c23709, ← c23710, ← c23711] at e_373_2
  have hr := e_373_2
  linear_combination hr

theorem publicBatchWrapper86_f7106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 15) = a (.wire 28 47) * a (.virt 5517) := by
  have c23712 := (publicBatchWrapper86_copies741 a h).1
  have c23713 := (publicBatchWrapper86_copies741 a h).2.1
  have c23714 := (publicBatchWrapper86_copies741 a h).2.2.1
  have e_373_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_3
  simp only [← c23712, ← c23713, ← c23714] at e_373_3
  have hr := e_373_3
  linear_combination hr

theorem publicBatchWrapper86_f7107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 19) = a (.wire 28 47) * a (.virt 5518) := by
  have c23715 := (publicBatchWrapper86_copies741 a h).2.2.2.1
  have c23716 := (publicBatchWrapper86_copies741 a h).2.2.2.2.1
  have c23717 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.1
  have e_373_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_4
  simp only [← c23715, ← c23716, ← c23717] at e_373_4
  have hr := e_373_4
  linear_combination hr

theorem publicBatchWrapper86_f7108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 23) = a (.wire 28 47) * a (.virt 5519) := by
  have c23718 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.1
  have c23719 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.1
  have c23720 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.1
  have e_373_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_5
  simp only [← c23718, ← c23719, ← c23720] at e_373_5
  have hr := e_373_5
  linear_combination hr

theorem publicBatchWrapper86_f7109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 27) = a (.wire 28 47) * a (.virt 5520) := by
  have c23721 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.1
  have c23722 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23723 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_6
  simp only [← c23721, ← c23722, ← c23723] at e_373_6
  have hr := e_373_6
  linear_combination hr

theorem publicBatchWrapper86_f7110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 31) = a (.wire 28 47) * a (.virt 5521) := by
  have c23724 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23725 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23726 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_7
  simp only [← c23724, ← c23725, ← c23726] at e_373_7
  have hr := e_373_7
  linear_combination hr

theorem publicBatchWrapper86_f7111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 35) = a (.wire 28 47) * a (.virt 5522) := by
  have c23727 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23728 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23729 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_8
  simp only [← c23727, ← c23728, ← c23729] at e_373_8
  have hr := e_373_8
  linear_combination hr

theorem publicBatchWrapper86_f7112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 39) = a (.wire 28 47) * a (.virt 5523) := by
  have c23730 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23731 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23732 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_9
  simp only [← c23730, ← c23731, ← c23732] at e_373_9
  have hr := e_373_9
  linear_combination hr

theorem publicBatchWrapper86_f7113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 43) = a (.wire 28 47) * a (.virt 5524) := by
  have c23733 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23734 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23735 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_10
  simp only [← c23733, ← c23734, ← c23735] at e_373_10
  have hr := e_373_10
  linear_combination hr

theorem publicBatchWrapper86_f7114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 47) = a (.wire 28 47) * a (.virt 5525) := by
  have c23736 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23737 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23738 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_11
  simp only [← c23736, ← c23737, ← c23738] at e_373_11
  have hr := e_373_11
  linear_combination hr

theorem publicBatchWrapper86_f7115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 51) = a (.wire 28 47) * a (.virt 5526) := by
  have c23739 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23740 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23741 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_12
  simp only [← c23739, ← c23740, ← c23741] at e_373_12
  have hr := e_373_12
  linear_combination hr

theorem publicBatchWrapper86_f7116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 55) = a (.wire 28 47) * a (.virt 5527) := by
  have c23742 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23743 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23744 := (publicBatchWrapper86_copies742 a h).1
  have e_373_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_13
  simp only [← c23742, ← c23743, ← c23744] at e_373_13
  have hr := e_373_13
  linear_combination hr

theorem publicBatchWrapper86_f7117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 59) = a (.wire 28 47) * a (.virt 5528) := by
  have c23745 := (publicBatchWrapper86_copies742 a h).2.1
  have c23746 := (publicBatchWrapper86_copies742 a h).2.2.1
  have c23747 := (publicBatchWrapper86_copies742 a h).2.2.2.1
  have e_373_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_14
  simp only [← c23745, ← c23746, ← c23747] at e_373_14
  have hr := e_373_14
  linear_combination hr

theorem publicBatchWrapper86_f7118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 63) = a (.wire 28 47) * a (.virt 5529) := by
  have c23748 := (publicBatchWrapper86_copies742 a h).2.2.2.2.1
  have c23749 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.1
  have c23750 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.1
  have e_373_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_15
  simp only [← c23748, ← c23749, ← c23750] at e_373_15
  have hr := e_373_15
  linear_combination hr

theorem publicBatchWrapper86_f7119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 67) = a (.wire 28 47) * a (.virt 5530) := by
  have c23751 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.1
  have c23752 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.1
  have c23753 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.1
  have e_373_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_16
  simp only [← c23751, ← c23752, ← c23753] at e_373_16
  have hr := e_373_16
  linear_combination hr

theorem publicBatchWrapper86_f7120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 71) = a (.wire 28 47) * a (.virt 5531) := by
  have c23754 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23755 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23756 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_17
  simp only [← c23754, ← c23755, ← c23756] at e_373_17
  have hr := e_373_17
  linear_combination hr

theorem publicBatchWrapper86_f7121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 75) = a (.wire 28 47) * a (.virt 5532) := by
  have c23757 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23758 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23759 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_18
  simp only [← c23757, ← c23758, ← c23759] at e_373_18
  have hr := e_373_18
  linear_combination hr

theorem publicBatchWrapper86_f7122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 79) = a (.wire 28 47) * a (.virt 5533) := by
  have c23760 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23761 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23762 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_19
  simp only [← c23760, ← c23761, ← c23762] at e_373_19
  have hr := e_373_19
  linear_combination hr

theorem publicBatchWrapper86_f7123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 3) = a (.wire 28 47) * a (.virt 5534) := by
  have c23763 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23764 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23765 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_0
  simp only [← c23763, ← c23764, ← c23765] at e_374_0
  have hr := e_374_0
  linear_combination hr

theorem publicBatchWrapper86_f7124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 7) = a (.wire 28 47) * a (.virt 5535) := by
  have c23766 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23767 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23768 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_1
  simp only [← c23766, ← c23767, ← c23768] at e_374_1
  have hr := e_374_1
  linear_combination hr

theorem publicBatchWrapper86_f7125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 11) = a (.wire 28 47) * a (.virt 5536) := by
  have c23769 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23770 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23771 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_2
  simp only [← c23769, ← c23770, ← c23771] at e_374_2
  have hr := e_374_2
  linear_combination hr

theorem publicBatchWrapper86_f7126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 15) = a (.wire 28 47) * a (.virt 5537) := by
  have c23772 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23773 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23774 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_3
  simp only [← c23772, ← c23773, ← c23774] at e_374_3
  have hr := e_374_3
  linear_combination hr

theorem publicBatchWrapper86_f7127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 19) = a (.wire 28 47) * a (.virt 5538) := by
  have c23775 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23776 := (publicBatchWrapper86_copies743 a h).1
  have c23777 := (publicBatchWrapper86_copies743 a h).2.1
  have e_374_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_4
  simp only [← c23775, ← c23776, ← c23777] at e_374_4
  have hr := e_374_4
  linear_combination hr

theorem publicBatchWrapper86_f7128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 23) = a (.wire 28 47) * a (.virt 5539) := by
  have c23778 := (publicBatchWrapper86_copies743 a h).2.2.1
  have c23779 := (publicBatchWrapper86_copies743 a h).2.2.2.1
  have c23780 := (publicBatchWrapper86_copies743 a h).2.2.2.2.1
  have e_374_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_5
  simp only [← c23778, ← c23779, ← c23780] at e_374_5
  have hr := e_374_5
  linear_combination hr

theorem publicBatchWrapper86_f7129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 27) = a (.wire 28 47) * a (.virt 5540) := by
  have c23781 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.1
  have c23782 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.1
  have c23783 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.1
  have e_374_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_6
  simp only [← c23781, ← c23782, ← c23783] at e_374_6
  have hr := e_374_6
  linear_combination hr

theorem publicBatchWrapper86_f7130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 31) = a (.wire 28 47) * a (.virt 5541) := by
  have c23784 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.1
  have c23785 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.1
  have c23786 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_374_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_7
  simp only [← c23784, ← c23785, ← c23786] at e_374_7
  have hr := e_374_7
  linear_combination hr

theorem publicBatchWrapper86_f7131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 35) = a (.wire 28 47) * a (.virt 5542) := by
  have c23787 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23788 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23789 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_8
  simp only [← c23787, ← c23788, ← c23789] at e_374_8
  have hr := e_374_8
  linear_combination hr

theorem publicBatchWrapper86_f7132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 39) = a (.wire 28 47) * a (.virt 5543) := by
  have c23790 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23791 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23792 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_9
  simp only [← c23790, ← c23791, ← c23792] at e_374_9
  have hr := e_374_9
  linear_combination hr

theorem publicBatchWrapper86_f7133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 43) = a (.wire 28 47) * a (.virt 5544) := by
  have c23793 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23794 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23795 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_10
  simp only [← c23793, ← c23794, ← c23795] at e_374_10
  have hr := e_374_10
  linear_combination hr

theorem publicBatchWrapper86_f7134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 47) = a (.wire 28 47) * a (.virt 5545) := by
  have c23796 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23797 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23798 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_11
  simp only [← c23796, ← c23797, ← c23798] at e_374_11
  have hr := e_374_11
  linear_combination hr

theorem publicBatchWrapper86_f7135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 51) = a (.wire 28 47) * a (.virt 5546) := by
  have c23799 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23800 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23801 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_12
  simp only [← c23799, ← c23800, ← c23801] at e_374_12
  have hr := e_374_12
  linear_combination hr

theorem publicBatchWrapper86_f7136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 55) = a (.wire 28 47) * a (.virt 5547) := by
  have c23802 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23803 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23804 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_13
  simp only [← c23802, ← c23803, ← c23804] at e_374_13
  have hr := e_374_13
  linear_combination hr

theorem publicBatchWrapper86_f7137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 59) = a (.wire 28 47) * a (.virt 5548) := by
  have c23805 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23806 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23807 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_374_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_14
  simp only [← c23805, ← c23806, ← c23807] at e_374_14
  have hr := e_374_14
  linear_combination hr

theorem publicBatchWrapper86_f7138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 63) = a (.wire 28 47) * a (.virt 5549) := by
  have c23808 := (publicBatchWrapper86_copies744 a h).1
  have c23809 := (publicBatchWrapper86_copies744 a h).2.1
  have c23810 := (publicBatchWrapper86_copies744 a h).2.2.1
  have e_374_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_15
  simp only [← c23808, ← c23809, ← c23810] at e_374_15
  have hr := e_374_15
  linear_combination hr

theorem publicBatchWrapper86_f7139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 67) = a (.wire 28 47) * a (.virt 5550) := by
  have c23811 := (publicBatchWrapper86_copies744 a h).2.2.2.1
  have c23812 := (publicBatchWrapper86_copies744 a h).2.2.2.2.1
  have c23813 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.1
  have e_374_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_16
  simp only [← c23811, ← c23812, ← c23813] at e_374_16
  have hr := e_374_16
  linear_combination hr

theorem publicBatchWrapper86_f7140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 71) = a (.wire 28 47) * a (.virt 5551) := by
  have c23814 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.1
  have c23815 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.1
  have c23816 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.1
  have e_374_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_17
  simp only [← c23814, ← c23815, ← c23816] at e_374_17
  have hr := e_374_17
  linear_combination hr

theorem publicBatchWrapper86_f7141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 75) = a (.wire 28 47) * a (.virt 5552) := by
  have c23817 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.1
  have c23818 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23819 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_18
  simp only [← c23817, ← c23818, ← c23819] at e_374_18
  have hr := e_374_18
  linear_combination hr

theorem publicBatchWrapper86_f7142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 79) = a (.wire 28 47) * a (.virt 5553) := by
  have c23820 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23821 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23822 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_19
  simp only [← c23820, ← c23821, ← c23822] at e_374_19
  have hr := e_374_19
  linear_combination hr

theorem publicBatchWrapper86_f7143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 3) = a (.wire 28 47) * a (.virt 5554) := by
  have c23823 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23824 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23825 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_0
  simp only [← c23823, ← c23824, ← c23825] at e_375_0
  have hr := e_375_0
  linear_combination hr

theorem publicBatchWrapper86_f7144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 7) = a (.wire 28 47) * a (.virt 5555) := by
  have c23826 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23827 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23828 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_1
  simp only [← c23826, ← c23827, ← c23828] at e_375_1
  have hr := e_375_1
  linear_combination hr

theorem publicBatchWrapper86_f7145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 11) = a (.wire 28 47) * a (.virt 5556) := by
  have c23829 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23830 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23831 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_2
  simp only [← c23829, ← c23830, ← c23831] at e_375_2
  have hr := e_375_2
  linear_combination hr

theorem publicBatchWrapper86_f7146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 15) = a (.wire 28 47) * a (.virt 5557) := by
  have c23832 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23833 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23834 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_3
  simp only [← c23832, ← c23833, ← c23834] at e_375_3
  have hr := e_375_3
  linear_combination hr

theorem publicBatchWrapper86_f7147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 19) = a (.wire 28 47) * a (.virt 5558) := by
  have c23835 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23836 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23837 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_4
  simp only [← c23835, ← c23836, ← c23837] at e_375_4
  have hr := e_375_4
  linear_combination hr

theorem publicBatchWrapper86_f7148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 23) = a (.wire 28 47) * a (.virt 5559) := by
  have c23838 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23839 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23840 := (publicBatchWrapper86_copies745 a h).1
  have e_375_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_5
  simp only [← c23838, ← c23839, ← c23840] at e_375_5
  have hr := e_375_5
  linear_combination hr

theorem publicBatchWrapper86_f7149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 27) = a (.wire 28 47) * a (.virt 5560) := by
  have c23841 := (publicBatchWrapper86_copies745 a h).2.1
  have c23842 := (publicBatchWrapper86_copies745 a h).2.2.1
  have c23843 := (publicBatchWrapper86_copies745 a h).2.2.2.1
  have e_375_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_6
  simp only [← c23841, ← c23842, ← c23843] at e_375_6
  have hr := e_375_6
  linear_combination hr

theorem publicBatchWrapper86_f7150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 31) = a (.wire 28 47) * a (.virt 5561) := by
  have c23844 := (publicBatchWrapper86_copies745 a h).2.2.2.2.1
  have c23845 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.1
  have c23846 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.1
  have e_375_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_7
  simp only [← c23844, ← c23845, ← c23846] at e_375_7
  have hr := e_375_7
  linear_combination hr

theorem publicBatchWrapper86_f7151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 35) = a (.wire 28 47) * a (.virt 5562) := by
  have c23847 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.1
  have c23848 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.1
  have c23849 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.1
  have e_375_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_8
  simp only [← c23847, ← c23848, ← c23849] at e_375_8
  have hr := e_375_8
  linear_combination hr

theorem publicBatchWrapper86_f7152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 39) = a (.wire 28 47) * a (.virt 5563) := by
  have c23850 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23851 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23852 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_9
  simp only [← c23850, ← c23851, ← c23852] at e_375_9
  have hr := e_375_9
  linear_combination hr

theorem publicBatchWrapper86_f7153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 43) = a (.wire 28 47) * a (.virt 5564) := by
  have c23853 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23854 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23855 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_10
  simp only [← c23853, ← c23854, ← c23855] at e_375_10
  have hr := e_375_10
  linear_combination hr

theorem publicBatchWrapper86_f7154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 47) = a (.wire 28 47) * a (.virt 5565) := by
  have c23856 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23857 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23858 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_11
  simp only [← c23856, ← c23857, ← c23858] at e_375_11
  have hr := e_375_11
  linear_combination hr

theorem publicBatchWrapper86_f7155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 51) = a (.wire 28 47) * a (.virt 5566) := by
  have c23859 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23860 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23861 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_12
  simp only [← c23859, ← c23860, ← c23861] at e_375_12
  have hr := e_375_12
  linear_combination hr

theorem publicBatchWrapper86_f7156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 55) = a (.wire 28 47) * a (.virt 5567) := by
  have c23862 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23863 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23864 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_13
  simp only [← c23862, ← c23863, ← c23864] at e_375_13
  have hr := e_375_13
  linear_combination hr

theorem publicBatchWrapper86_f7157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 59) = a (.wire 28 47) * a (.virt 5568) := by
  have c23865 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23866 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23867 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_14
  simp only [← c23865, ← c23866, ← c23867] at e_375_14
  have hr := e_375_14
  linear_combination hr

theorem publicBatchWrapper86_f7158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 63) = a (.wire 28 47) * a (.virt 5569) := by
  have c23868 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23869 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23870 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_15
  simp only [← c23868, ← c23869, ← c23870] at e_375_15
  have hr := e_375_15
  linear_combination hr

theorem publicBatchWrapper86_f7159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 67) = a (.wire 30 3) * a (.virt 5610) := by
  have c23871 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23872 := (publicBatchWrapper86_copies746 a h).1
  have c23873 := (publicBatchWrapper86_copies746 a h).2.1
  have e_375_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_16
  simp only [← c23871, ← c23872, ← c23873] at e_375_16
  have hr := e_375_16
  linear_combination hr

theorem publicBatchWrapper86_f7160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 71) = a (.wire 30 3) * a (.virt 5611) := by
  have c23874 := (publicBatchWrapper86_copies746 a h).2.2.1
  have c23875 := (publicBatchWrapper86_copies746 a h).2.2.2.1
  have c23876 := (publicBatchWrapper86_copies746 a h).2.2.2.2.1
  have e_375_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_17
  simp only [← c23874, ← c23875, ← c23876] at e_375_17
  have hr := e_375_17
  linear_combination hr

theorem publicBatchWrapper86_f7161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 75) = a (.wire 30 3) * a (.virt 5612) := by
  have c23877 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.1
  have c23878 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.1
  have c23879 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.1
  have e_375_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_18
  simp only [← c23877, ← c23878, ← c23879] at e_375_18
  have hr := e_375_18
  linear_combination hr

theorem publicBatchWrapper86_f7162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 79) = a (.wire 30 3) * a (.virt 5613) := by
  have c23880 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.1
  have c23881 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.1
  have c23882 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_375_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_19
  simp only [← c23880, ← c23881, ← c23882] at e_375_19
  have hr := e_375_19
  linear_combination hr

theorem publicBatchWrapper86_f7163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 3) = a (.wire 30 3) * a (.virt 5614) := by
  have c23883 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23884 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23885 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_0
  simp only [← c23883, ← c23884, ← c23885] at e_376_0
  have hr := e_376_0
  linear_combination hr

theorem publicBatchWrapper86_f7164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 7) = a (.wire 30 3) * a (.virt 5615) := by
  have c23886 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23887 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23888 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_1
  simp only [← c23886, ← c23887, ← c23888] at e_376_1
  have hr := e_376_1
  linear_combination hr

theorem publicBatchWrapper86_f7165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 11) = a (.wire 30 3) * a (.virt 5616) := by
  have c23889 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23890 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23891 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_2
  simp only [← c23889, ← c23890, ← c23891] at e_376_2
  have hr := e_376_2
  linear_combination hr

theorem publicBatchWrapper86_f7166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 15) = a (.wire 30 3) * a (.virt 5617) := by
  have c23892 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23893 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23894 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_3
  simp only [← c23892, ← c23893, ← c23894] at e_376_3
  have hr := e_376_3
  linear_combination hr

theorem publicBatchWrapper86_f7167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 19) = a (.wire 30 3) * a (.virt 5618) := by
  have c23895 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23896 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23897 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_4
  simp only [← c23895, ← c23896, ← c23897] at e_376_4
  have hr := e_376_4
  linear_combination hr

theorem publicBatchWrapper86_f7168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 23) = a (.wire 30 3) * a (.virt 5619) := by
  have c23898 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23899 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23900 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_5
  simp only [← c23898, ← c23899, ← c23900] at e_376_5
  have hr := e_376_5
  linear_combination hr

theorem publicBatchWrapper86_f7169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 27) = a (.wire 30 3) * a (.virt 5620) := by
  have c23901 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23902 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23903 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_376_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_6
  simp only [← c23901, ← c23902, ← c23903] at e_376_6
  have hr := e_376_6
  linear_combination hr

theorem publicBatchWrapper86_f7170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 31) = a (.wire 30 3) * a (.virt 5621) := by
  have c23904 := (publicBatchWrapper86_copies747 a h).1
  have c23905 := (publicBatchWrapper86_copies747 a h).2.1
  have c23906 := (publicBatchWrapper86_copies747 a h).2.2.1
  have e_376_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_7
  simp only [← c23904, ← c23905, ← c23906] at e_376_7
  have hr := e_376_7
  linear_combination hr

theorem publicBatchWrapper86_f7171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 35) = a (.wire 30 3) * a (.virt 5622) := by
  have c23907 := (publicBatchWrapper86_copies747 a h).2.2.2.1
  have c23908 := (publicBatchWrapper86_copies747 a h).2.2.2.2.1
  have c23909 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.1
  have e_376_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_8
  simp only [← c23907, ← c23908, ← c23909] at e_376_8
  have hr := e_376_8
  linear_combination hr

theorem publicBatchWrapper86_f7172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 39) = a (.wire 30 3) * a (.virt 5623) := by
  have c23910 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.1
  have c23911 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.1
  have c23912 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.1
  have e_376_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_9
  simp only [← c23910, ← c23911, ← c23912] at e_376_9
  have hr := e_376_9
  linear_combination hr

theorem publicBatchWrapper86_f7173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 43) = a (.wire 30 3) * a (.virt 5624) := by
  have c23913 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.1
  have c23914 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23915 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_10
  simp only [← c23913, ← c23914, ← c23915] at e_376_10
  have hr := e_376_10
  linear_combination hr

theorem publicBatchWrapper86_f7174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 47) = a (.wire 30 3) * a (.virt 5625) := by
  have c23916 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23917 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23918 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_11
  simp only [← c23916, ← c23917, ← c23918] at e_376_11
  have hr := e_376_11
  linear_combination hr

theorem publicBatchWrapper86_f7175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 51) = a (.wire 30 3) * a (.virt 5626) := by
  have c23919 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23920 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23921 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_12
  simp only [← c23919, ← c23920, ← c23921] at e_376_12
  have hr := e_376_12
  linear_combination hr

theorem publicBatchWrapper86_f7176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 55) = a (.wire 30 3) * a (.virt 5627) := by
  have c23922 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23923 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23924 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_13
  simp only [← c23922, ← c23923, ← c23924] at e_376_13
  have hr := e_376_13
  linear_combination hr

theorem publicBatchWrapper86_f7177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 59) = a (.wire 30 3) * a (.virt 5628) := by
  have c23925 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23926 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23927 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_14
  simp only [← c23925, ← c23926, ← c23927] at e_376_14
  have hr := e_376_14
  linear_combination hr

theorem publicBatchWrapper86_f7178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 63) = a (.wire 30 3) * a (.virt 5629) := by
  have c23928 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23929 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23930 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_15
  simp only [← c23928, ← c23929, ← c23930] at e_376_15
  have hr := e_376_15
  linear_combination hr

theorem publicBatchWrapper86_f7179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 67) = a (.wire 30 3) * a (.virt 5630) := by
  have c23931 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23932 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23933 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_16
  simp only [← c23931, ← c23932, ← c23933] at e_376_16
  have hr := e_376_16
  linear_combination hr

theorem publicBatchWrapper86_f7180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 71) = a (.wire 30 3) * a (.virt 5631) := by
  have c23934 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23935 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23936 := (publicBatchWrapper86_copies748 a h).1
  have e_376_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_17
  simp only [← c23934, ← c23935, ← c23936] at e_376_17
  have hr := e_376_17
  linear_combination hr

theorem publicBatchWrapper86_f7181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 75) = a (.wire 30 3) * a (.virt 5632) := by
  have c23937 := (publicBatchWrapper86_copies748 a h).2.1
  have c23938 := (publicBatchWrapper86_copies748 a h).2.2.1
  have c23939 := (publicBatchWrapper86_copies748 a h).2.2.2.1
  have e_376_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_18
  simp only [← c23937, ← c23938, ← c23939] at e_376_18
  have hr := e_376_18
  linear_combination hr

theorem publicBatchWrapper86_f7182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 79) = a (.wire 30 3) * a (.virt 5633) := by
  have c23940 := (publicBatchWrapper86_copies748 a h).2.2.2.2.1
  have c23941 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.1
  have c23942 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.1
  have e_376_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_19
  simp only [← c23940, ← c23941, ← c23942] at e_376_19
  have hr := e_376_19
  linear_combination hr

theorem publicBatchWrapper86_f7183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 3) = a (.wire 30 3) * a (.virt 5634) := by
  have c23943 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.1
  have c23944 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.1
  have c23945 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.1
  have e_377_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_0
  simp only [← c23943, ← c23944, ← c23945] at e_377_0
  have hr := e_377_0
  linear_combination hr

theorem publicBatchWrapper86_f7184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 7) = a (.wire 30 3) * a (.virt 5635) := by
  have c23946 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23947 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23948 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_1
  simp only [← c23946, ← c23947, ← c23948] at e_377_1
  have hr := e_377_1
  linear_combination hr

theorem publicBatchWrapper86_f7185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 11) = a (.wire 30 3) * a (.virt 5636) := by
  have c23949 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23950 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23951 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_2
  simp only [← c23949, ← c23950, ← c23951] at e_377_2
  have hr := e_377_2
  linear_combination hr

theorem publicBatchWrapper86_f7186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 15) = a (.wire 30 3) * a (.virt 5637) := by
  have c23952 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23953 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23954 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_3
  simp only [← c23952, ← c23953, ← c23954] at e_377_3
  have hr := e_377_3
  linear_combination hr

theorem publicBatchWrapper86_f7187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 19) = a (.wire 30 3) * a (.virt 5638) := by
  have c23955 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23956 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23957 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_4
  simp only [← c23955, ← c23956, ← c23957] at e_377_4
  have hr := e_377_4
  linear_combination hr

theorem publicBatchWrapper86_f7188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 23) = a (.wire 30 3) * a (.virt 5639) := by
  have c23958 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23959 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23960 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_5
  simp only [← c23958, ← c23959, ← c23960] at e_377_5
  have hr := e_377_5
  linear_combination hr

theorem publicBatchWrapper86_f7189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 27) = a (.wire 30 3) * a (.virt 5640) := by
  have c23961 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23962 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23963 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_6
  simp only [← c23961, ← c23962, ← c23963] at e_377_6
  have hr := e_377_6
  linear_combination hr

theorem publicBatchWrapper86_f7190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 31) = a (.wire 30 3) * a (.virt 5641) := by
  have c23964 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23965 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23966 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_7
  simp only [← c23964, ← c23965, ← c23966] at e_377_7
  have hr := e_377_7
  linear_combination hr

theorem publicBatchWrapper86_f7191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 35) = a (.wire 30 3) * a (.virt 5642) := by
  have c23967 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23968 := (publicBatchWrapper86_copies749 a h).1
  have c23969 := (publicBatchWrapper86_copies749 a h).2.1
  have e_377_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_8
  simp only [← c23967, ← c23968, ← c23969] at e_377_8
  have hr := e_377_8
  linear_combination hr

theorem publicBatchWrapper86_f7192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 39) = a (.wire 30 3) * a (.virt 5643) := by
  have c23970 := (publicBatchWrapper86_copies749 a h).2.2.1
  have c23971 := (publicBatchWrapper86_copies749 a h).2.2.2.1
  have c23972 := (publicBatchWrapper86_copies749 a h).2.2.2.2.1
  have e_377_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_9
  simp only [← c23970, ← c23971, ← c23972] at e_377_9
  have hr := e_377_9
  linear_combination hr

theorem publicBatchWrapper86_f7193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 43) = a (.wire 30 3) * a (.virt 5644) := by
  have c23973 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.1
  have c23974 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.1
  have c23975 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.1
  have e_377_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_10
  simp only [← c23973, ← c23974, ← c23975] at e_377_10
  have hr := e_377_10
  linear_combination hr

theorem publicBatchWrapper86_f7194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 47) = a (.wire 30 3) * a (.virt 5645) := by
  have c23976 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.1
  have c23977 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.1
  have c23978 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_377_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_11
  simp only [← c23976, ← c23977, ← c23978] at e_377_11
  have hr := e_377_11
  linear_combination hr

theorem publicBatchWrapper86_f7195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 51) = a (.wire 30 3) * a (.virt 5646) := by
  have c23979 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23980 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23981 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_12
  simp only [← c23979, ← c23980, ← c23981] at e_377_12
  have hr := e_377_12
  linear_combination hr

theorem publicBatchWrapper86_f7196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 55) = a (.wire 30 3) * a (.virt 5647) := by
  have c23982 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23983 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23984 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_13
  simp only [← c23982, ← c23983, ← c23984] at e_377_13
  have hr := e_377_13
  linear_combination hr

theorem publicBatchWrapper86_f7197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 59) = a (.wire 30 3) * a (.virt 5648) := by
  have c23985 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23986 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23987 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_14
  simp only [← c23985, ← c23986, ← c23987] at e_377_14
  have hr := e_377_14
  linear_combination hr

theorem publicBatchWrapper86_f7198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 63) = a (.wire 30 3) * a (.virt 5649) := by
  have c23988 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23989 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23990 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_15
  simp only [← c23988, ← c23989, ← c23990] at e_377_15
  have hr := e_377_15
  linear_combination hr

theorem publicBatchWrapper86_f7199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 67) = a (.wire 30 3) * a (.virt 5650) := by
  have c23991 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23992 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23993 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_16
  simp only [← c23991, ← c23992, ← c23993] at e_377_16
  have hr := e_377_16
  linear_combination hr

theorem publicBatchWrapper86_f7200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 71) = a (.wire 30 3) * a (.virt 5651) := by
  have c23994 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23995 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23996 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_17
  simp only [← c23994, ← c23995, ← c23996] at e_377_17
  have hr := e_377_17
  linear_combination hr

theorem publicBatchWrapper86_f7201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 75) = a (.wire 30 3) * a (.virt 5652) := by
  have c23997 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23998 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23999 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_377_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_18
  simp only [← c23997, ← c23998, ← c23999] at e_377_18
  have hr := e_377_18
  linear_combination hr

theorem publicBatchWrapper86_f7202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 79) = a (.wire 30 3) * a (.virt 5653) := by
  have c24000 := (publicBatchWrapper86_copies750 a h).1
  have c24001 := (publicBatchWrapper86_copies750 a h).2.1
  have c24002 := (publicBatchWrapper86_copies750 a h).2.2.1
  have e_377_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_19
  simp only [← c24000, ← c24001, ← c24002] at e_377_19
  have hr := e_377_19
  linear_combination hr

theorem publicBatchWrapper86_f7203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 3) = a (.wire 30 3) * a (.virt 5654) := by
  have c24003 := (publicBatchWrapper86_copies750 a h).2.2.2.1
  have c24004 := (publicBatchWrapper86_copies750 a h).2.2.2.2.1
  have c24005 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.1
  have e_378_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_0
  simp only [← c24003, ← c24004, ← c24005] at e_378_0
  have hr := e_378_0
  linear_combination hr

theorem publicBatchWrapper86_f7204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 7) = a (.wire 30 3) * a (.virt 5655) := by
  have c24006 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.1
  have c24007 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.1
  have c24008 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.1
  have e_378_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_1
  simp only [← c24006, ← c24007, ← c24008] at e_378_1
  have hr := e_378_1
  linear_combination hr

theorem publicBatchWrapper86_f7205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 11) = a (.wire 30 3) * a (.virt 5656) := by
  have c24009 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.1
  have c24010 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24011 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_2
  simp only [← c24009, ← c24010, ← c24011] at e_378_2
  have hr := e_378_2
  linear_combination hr

theorem publicBatchWrapper86_f7206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 15) = a (.wire 30 3) * a (.virt 5657) := by
  have c24012 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24013 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24014 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_3
  simp only [← c24012, ← c24013, ← c24014] at e_378_3
  have hr := e_378_3
  linear_combination hr

theorem publicBatchWrapper86_f7207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 19) = a (.wire 30 3) * a (.virt 5658) := by
  have c24015 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24016 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24017 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_4
  simp only [← c24015, ← c24016, ← c24017] at e_378_4
  have hr := e_378_4
  linear_combination hr

theorem publicBatchWrapper86_f7208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 23) = a (.wire 30 3) * a (.virt 5659) := by
  have c24018 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24019 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24020 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_5
  simp only [← c24018, ← c24019, ← c24020] at e_378_5
  have hr := e_378_5
  linear_combination hr

theorem publicBatchWrapper86_f7209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 27) = a (.wire 30 3) * a (.virt 5660) := by
  have c24021 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24022 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24023 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_6
  simp only [← c24021, ← c24022, ← c24023] at e_378_6
  have hr := e_378_6
  linear_combination hr

theorem publicBatchWrapper86_f7210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 31) = a (.wire 30 3) * a (.virt 5661) := by
  have c24024 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24025 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24026 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_7
  simp only [← c24024, ← c24025, ← c24026] at e_378_7
  have hr := e_378_7
  linear_combination hr

theorem publicBatchWrapper86_f7211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 35) = a (.wire 30 3) * a (.virt 5662) := by
  have c24027 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24028 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24029 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_8
  simp only [← c24027, ← c24028, ← c24029] at e_378_8
  have hr := e_378_8
  linear_combination hr

theorem publicBatchWrapper86_f7212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 39) = a (.wire 30 3) * a (.virt 5663) := by
  have c24030 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24031 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24032 := (publicBatchWrapper86_copies751 a h).1
  have e_378_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_9
  simp only [← c24030, ← c24031, ← c24032] at e_378_9
  have hr := e_378_9
  linear_combination hr

theorem publicBatchWrapper86_f7213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 43) = a (.wire 30 3) * a (.virt 5664) := by
  have c24033 := (publicBatchWrapper86_copies751 a h).2.1
  have c24034 := (publicBatchWrapper86_copies751 a h).2.2.1
  have c24035 := (publicBatchWrapper86_copies751 a h).2.2.2.1
  have e_378_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_10
  simp only [← c24033, ← c24034, ← c24035] at e_378_10
  have hr := e_378_10
  linear_combination hr

theorem publicBatchWrapper86_f7214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 47) = a (.wire 30 3) * a (.virt 5665) := by
  have c24036 := (publicBatchWrapper86_copies751 a h).2.2.2.2.1
  have c24037 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.1
  have c24038 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.1
  have e_378_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_11
  simp only [← c24036, ← c24037, ← c24038] at e_378_11
  have hr := e_378_11
  linear_combination hr

theorem publicBatchWrapper86_f7215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 51) = a (.wire 30 3) * a (.virt 5666) := by
  have c24039 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.1
  have c24040 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.1
  have c24041 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.1
  have e_378_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_12
  simp only [← c24039, ← c24040, ← c24041] at e_378_12
  have hr := e_378_12
  linear_combination hr

theorem publicBatchWrapper86_f7216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 55) = a (.wire 30 3) * a (.virt 5667) := by
  have c24042 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24043 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24044 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_13
  simp only [← c24042, ← c24043, ← c24044] at e_378_13
  have hr := e_378_13
  linear_combination hr

theorem publicBatchWrapper86_f7217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 59) = a (.wire 30 3) * a (.virt 5668) := by
  have c24045 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24046 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24047 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_14
  simp only [← c24045, ← c24046, ← c24047] at e_378_14
  have hr := e_378_14
  linear_combination hr

theorem publicBatchWrapper86_f7218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 63) = a (.wire 30 3) * a (.virt 5669) := by
  have c24048 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24049 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24050 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_15
  simp only [← c24048, ← c24049, ← c24050] at e_378_15
  have hr := e_378_15
  linear_combination hr

theorem publicBatchWrapper86_f7219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 67) = a (.wire 30 3) * a (.virt 5670) := by
  have c24051 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24052 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24053 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_16
  simp only [← c24051, ← c24052, ← c24053] at e_378_16
  have hr := e_378_16
  linear_combination hr

theorem publicBatchWrapper86_f7220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 71) = a (.wire 30 3) * a (.virt 5671) := by
  have c24054 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24055 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24056 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_17
  simp only [← c24054, ← c24055, ← c24056] at e_378_17
  have hr := e_378_17
  linear_combination hr

theorem publicBatchWrapper86_f7221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 75) = a (.wire 30 3) * a (.virt 5672) := by
  have c24057 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24058 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24059 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_18
  simp only [← c24057, ← c24058, ← c24059] at e_378_18
  have hr := e_378_18
  linear_combination hr

theorem publicBatchWrapper86_f7222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 79) = a (.wire 30 3) * a (.virt 5673) := by
  have c24060 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24061 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24062 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_19
  simp only [← c24060, ← c24061, ← c24062] at e_378_19
  have hr := e_378_19
  linear_combination hr

theorem publicBatchWrapper86_f7223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 3) = a (.wire 30 3) * a (.virt 5674) := by
  have c24063 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24064 := (publicBatchWrapper86_copies752 a h).1
  have c24065 := (publicBatchWrapper86_copies752 a h).2.1
  have e_379_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_0
  simp only [← c24063, ← c24064, ← c24065] at e_379_0
  have hr := e_379_0
  linear_combination hr

theorem publicBatchWrapper86_f7224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 7) = a (.wire 30 3) * a (.virt 5675) := by
  have c24066 := (publicBatchWrapper86_copies752 a h).2.2.1
  have c24067 := (publicBatchWrapper86_copies752 a h).2.2.2.1
  have c24068 := (publicBatchWrapper86_copies752 a h).2.2.2.2.1
  have e_379_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_1
  simp only [← c24066, ← c24067, ← c24068] at e_379_1
  have hr := e_379_1
  linear_combination hr

theorem publicBatchWrapper86_f7225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 11) = a (.wire 30 3) * a (.virt 5676) := by
  have c24069 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.1
  have c24070 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.1
  have c24071 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.1
  have e_379_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_2
  simp only [← c24069, ← c24070, ← c24071] at e_379_2
  have hr := e_379_2
  linear_combination hr

theorem publicBatchWrapper86_f7226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 15) = a (.wire 30 3) * a (.virt 5677) := by
  have c24072 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.1
  have c24073 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.1
  have c24074 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_379_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_3
  simp only [← c24072, ← c24073, ← c24074] at e_379_3
  have hr := e_379_3
  linear_combination hr

theorem publicBatchWrapper86_f7227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 19) = a (.wire 30 3) * a (.virt 5678) := by
  have c24075 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24076 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24077 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_4
  simp only [← c24075, ← c24076, ← c24077] at e_379_4
  have hr := e_379_4
  linear_combination hr

theorem publicBatchWrapper86_f7228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 23) = a (.wire 30 3) * a (.virt 5679) := by
  have c24078 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24079 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24080 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_5
  simp only [← c24078, ← c24079, ← c24080] at e_379_5
  have hr := e_379_5
  linear_combination hr

theorem publicBatchWrapper86_f7229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 27) = a (.wire 30 3) * a (.virt 5680) := by
  have c24081 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24082 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24083 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_6
  simp only [← c24081, ← c24082, ← c24083] at e_379_6
  have hr := e_379_6
  linear_combination hr

theorem publicBatchWrapper86_f7230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 31) = a (.wire 30 3) * a (.virt 5681) := by
  have c24084 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24085 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24086 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_7
  simp only [← c24084, ← c24085, ← c24086] at e_379_7
  have hr := e_379_7
  linear_combination hr

theorem publicBatchWrapper86_f7231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 35) = a (.wire 30 3) * a (.virt 5682) := by
  have c24087 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24088 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24089 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_8
  simp only [← c24087, ← c24088, ← c24089] at e_379_8
  have hr := e_379_8
  linear_combination hr

theorem publicBatchWrapper86_f7232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 39) = a (.wire 30 3) * a (.virt 5683) := by
  have c24090 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24091 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24092 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_9
  simp only [← c24090, ← c24091, ← c24092] at e_379_9
  have hr := e_379_9
  linear_combination hr

theorem publicBatchWrapper86_f7233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 43) = a (.wire 30 3) * a (.virt 5684) := by
  have c24093 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24094 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24095 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_379_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_10
  simp only [← c24093, ← c24094, ← c24095] at e_379_10
  have hr := e_379_10
  linear_combination hr

theorem publicBatchWrapper86_f7234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 47) = a (.wire 30 3) * a (.virt 5685) := by
  have c24096 := (publicBatchWrapper86_copies753 a h).1
  have c24097 := (publicBatchWrapper86_copies753 a h).2.1
  have c24098 := (publicBatchWrapper86_copies753 a h).2.2.1
  have e_379_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_11
  simp only [← c24096, ← c24097, ← c24098] at e_379_11
  have hr := e_379_11
  linear_combination hr

theorem publicBatchWrapper86_f7235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 51) = a (.wire 30 3) * a (.virt 5686) := by
  have c24099 := (publicBatchWrapper86_copies753 a h).2.2.2.1
  have c24100 := (publicBatchWrapper86_copies753 a h).2.2.2.2.1
  have c24101 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.1
  have e_379_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_12
  simp only [← c24099, ← c24100, ← c24101] at e_379_12
  have hr := e_379_12
  linear_combination hr

theorem publicBatchWrapper86_f7236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 55) = a (.wire 30 3) * a (.virt 5687) := by
  have c24102 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.1
  have c24103 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.1
  have c24104 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.1
  have e_379_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_13
  simp only [← c24102, ← c24103, ← c24104] at e_379_13
  have hr := e_379_13
  linear_combination hr

theorem publicBatchWrapper86_f7237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 59) = a (.wire 30 3) * a (.virt 5688) := by
  have c24105 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.1
  have c24106 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24107 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_14
  simp only [← c24105, ← c24106, ← c24107] at e_379_14
  have hr := e_379_14
  linear_combination hr

theorem publicBatchWrapper86_f7238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 63) = a (.wire 30 3) * a (.virt 5689) := by
  have c24108 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24109 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24110 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_15
  simp only [← c24108, ← c24109, ← c24110] at e_379_15
  have hr := e_379_15
  linear_combination hr

theorem publicBatchWrapper86_f7239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 67) = a (.wire 30 3) * a (.virt 5690) := by
  have c24111 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24112 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24113 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_16
  simp only [← c24111, ← c24112, ← c24113] at e_379_16
  have hr := e_379_16
  linear_combination hr

theorem publicBatchWrapper86_f7240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 71) = a (.wire 30 3) * a (.virt 5691) := by
  have c24114 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24115 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24116 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_17
  simp only [← c24114, ← c24115, ← c24116] at e_379_17
  have hr := e_379_17
  linear_combination hr

theorem publicBatchWrapper86_f7241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 75) = a (.wire 30 3) * a (.virt 5692) := by
  have c24117 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24118 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24119 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_18
  simp only [← c24117, ← c24118, ← c24119] at e_379_18
  have hr := e_379_18
  linear_combination hr

theorem publicBatchWrapper86_f7242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 79) = a (.wire 30 3) * a (.virt 5693) := by
  have c24120 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24121 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24122 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_19
  simp only [← c24120, ← c24121, ← c24122] at e_379_19
  have hr := e_379_19
  linear_combination hr

theorem publicBatchWrapper86_f7243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 3) = a (.wire 30 3) * a (.virt 5694) := by
  have c24123 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24124 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24125 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_0
  simp only [← c24123, ← c24124, ← c24125] at e_380_0
  have hr := e_380_0
  linear_combination hr

theorem publicBatchWrapper86_f7244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 7) = a (.wire 30 3) * a (.virt 5695) := by
  have c24126 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24127 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24128 := (publicBatchWrapper86_copies754 a h).1
  have e_380_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_1
  simp only [← c24126, ← c24127, ← c24128] at e_380_1
  have hr := e_380_1
  linear_combination hr

theorem publicBatchWrapper86_f7245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 11) = a (.wire 30 3) * a (.virt 5696) := by
  have c24129 := (publicBatchWrapper86_copies754 a h).2.1
  have c24130 := (publicBatchWrapper86_copies754 a h).2.2.1
  have c24131 := (publicBatchWrapper86_copies754 a h).2.2.2.1
  have e_380_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_2
  simp only [← c24129, ← c24130, ← c24131] at e_380_2
  have hr := e_380_2
  linear_combination hr

theorem publicBatchWrapper86_f7246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 15) = a (.wire 30 3) * a (.virt 5697) := by
  have c24132 := (publicBatchWrapper86_copies754 a h).2.2.2.2.1
  have c24133 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.1
  have c24134 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.1
  have e_380_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_3
  simp only [← c24132, ← c24133, ← c24134] at e_380_3
  have hr := e_380_3
  linear_combination hr

theorem publicBatchWrapper86_f7247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 19) = a (.wire 30 3) * a (.virt 5698) := by
  have c24135 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.1
  have c24136 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.1
  have c24137 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.1
  have e_380_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_4
  simp only [← c24135, ← c24136, ← c24137] at e_380_4
  have hr := e_380_4
  linear_combination hr

theorem publicBatchWrapper86_f7248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 23) = a (.wire 30 3) * a (.virt 5699) := by
  have c24138 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24139 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24140 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_5
  simp only [← c24138, ← c24139, ← c24140] at e_380_5
  have hr := e_380_5
  linear_combination hr

theorem publicBatchWrapper86_f7249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 27) = a (.wire 30 3) * a (.virt 5700) := by
  have c24141 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24142 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24143 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_6
  simp only [← c24141, ← c24142, ← c24143] at e_380_6
  have hr := e_380_6
  linear_combination hr

theorem publicBatchWrapper86_f7250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 31) = a (.wire 30 3) * a (.virt 5701) := by
  have c24144 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24145 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24146 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_7
  simp only [← c24144, ← c24145, ← c24146] at e_380_7
  have hr := e_380_7
  linear_combination hr

theorem publicBatchWrapper86_f7251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 35) = a (.wire 30 3) * a (.virt 5702) := by
  have c24147 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24148 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24149 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_8
  simp only [← c24147, ← c24148, ← c24149] at e_380_8
  have hr := e_380_8
  linear_combination hr

theorem publicBatchWrapper86_f7252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 39) = a (.wire 30 3) * a (.virt 5703) := by
  have c24150 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24151 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24152 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_9
  simp only [← c24150, ← c24151, ← c24152] at e_380_9
  have hr := e_380_9
  linear_combination hr

theorem publicBatchWrapper86_f7253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 43) = a (.wire 30 3) * a (.virt 5704) := by
  have c24153 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24154 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24155 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_10
  simp only [← c24153, ← c24154, ← c24155] at e_380_10
  have hr := e_380_10
  linear_combination hr

theorem publicBatchWrapper86_f7254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 47) = a (.wire 30 3) * a (.virt 5705) := by
  have c24156 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24157 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24158 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_11
  simp only [← c24156, ← c24157, ← c24158] at e_380_11
  have hr := e_380_11
  linear_combination hr

theorem publicBatchWrapper86_f7255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 51) = a (.wire 30 3) * a (.virt 5706) := by
  have c24159 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24160 := (publicBatchWrapper86_copies755 a h).1
  have c24161 := (publicBatchWrapper86_copies755 a h).2.1
  have e_380_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_12
  simp only [← c24159, ← c24160, ← c24161] at e_380_12
  have hr := e_380_12
  linear_combination hr

theorem publicBatchWrapper86_f7256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 55) = a (.wire 30 3) * a (.virt 5707) := by
  have c24162 := (publicBatchWrapper86_copies755 a h).2.2.1
  have c24163 := (publicBatchWrapper86_copies755 a h).2.2.2.1
  have c24164 := (publicBatchWrapper86_copies755 a h).2.2.2.2.1
  have e_380_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_13
  simp only [← c24162, ← c24163, ← c24164] at e_380_13
  have hr := e_380_13
  linear_combination hr

theorem publicBatchWrapper86_f7257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 59) = a (.wire 30 3) * a (.virt 5708) := by
  have c24165 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.1
  have c24166 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.1
  have c24167 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.1
  have e_380_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_14
  simp only [← c24165, ← c24166, ← c24167] at e_380_14
  have hr := e_380_14
  linear_combination hr

theorem publicBatchWrapper86_f7258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 63) = a (.wire 30 3) * a (.virt 5709) := by
  have c24168 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.1
  have c24169 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.1
  have c24170 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_380_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_15
  simp only [← c24168, ← c24169, ← c24170] at e_380_15
  have hr := e_380_15
  linear_combination hr

theorem publicBatchWrapper86_f7259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 67) = a (.wire 30 3) * a (.virt 5710) := by
  have c24171 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24172 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24173 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_16
  simp only [← c24171, ← c24172, ← c24173] at e_380_16
  have hr := e_380_16
  linear_combination hr

theorem publicBatchWrapper86_f7260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 71) = a (.wire 30 3) * a (.virt 5711) := by
  have c24174 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24175 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24176 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_17
  simp only [← c24174, ← c24175, ← c24176] at e_380_17
  have hr := e_380_17
  linear_combination hr

theorem publicBatchWrapper86_f7261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 75) = a (.wire 30 3) * a (.virt 5712) := by
  have c24177 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24178 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24179 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_18
  simp only [← c24177, ← c24178, ← c24179] at e_380_18
  have hr := e_380_18
  linear_combination hr

theorem publicBatchWrapper86_f7262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 79) = a (.wire 30 3) * a (.virt 5713) := by
  have c24180 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24181 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24182 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_19
  simp only [← c24180, ← c24181, ← c24182] at e_380_19
  have hr := e_380_19
  linear_combination hr

theorem publicBatchWrapper86_f7263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 3) = a (.wire 30 3) * a (.virt 5714) := by
  have c24183 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24184 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24185 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_0
  simp only [← c24183, ← c24184, ← c24185] at e_381_0
  have hr := e_381_0
  linear_combination hr

theorem publicBatchWrapper86_f7264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 7) = a (.wire 30 3) * a (.virt 5715) := by
  have c24186 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24187 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24188 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_1
  simp only [← c24186, ← c24187, ← c24188] at e_381_1
  have hr := e_381_1
  linear_combination hr

theorem publicBatchWrapper86_f7265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 11) = a (.wire 30 3) * a (.virt 5716) := by
  have c24189 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24190 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24191 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_381_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_2
  simp only [← c24189, ← c24190, ← c24191] at e_381_2
  have hr := e_381_2
  linear_combination hr

theorem publicBatchWrapper86_f7266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 15) = a (.wire 30 3) * a (.virt 5717) := by
  have c24192 := (publicBatchWrapper86_copies756 a h).1
  have c24193 := (publicBatchWrapper86_copies756 a h).2.1
  have c24194 := (publicBatchWrapper86_copies756 a h).2.2.1
  have e_381_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_3
  simp only [← c24192, ← c24193, ← c24194] at e_381_3
  have hr := e_381_3
  linear_combination hr

theorem publicBatchWrapper86_f7267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 19) = a (.wire 30 3) * a (.virt 5718) := by
  have c24195 := (publicBatchWrapper86_copies756 a h).2.2.2.1
  have c24196 := (publicBatchWrapper86_copies756 a h).2.2.2.2.1
  have c24197 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.1
  have e_381_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_4
  simp only [← c24195, ← c24196, ← c24197] at e_381_4
  have hr := e_381_4
  linear_combination hr

theorem publicBatchWrapper86_f7268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 23) = a (.wire 30 3) * a (.virt 5719) := by
  have c24198 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.1
  have c24199 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.1
  have c24200 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.1
  have e_381_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_5
  simp only [← c24198, ← c24199, ← c24200] at e_381_5
  have hr := e_381_5
  linear_combination hr

theorem publicBatchWrapper86_f7269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 27) = a (.wire 30 3) * a (.virt 5720) := by
  have c24201 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.1
  have c24202 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24203 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_6
  simp only [← c24201, ← c24202, ← c24203] at e_381_6
  have hr := e_381_6
  linear_combination hr

theorem publicBatchWrapper86_f7270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 31) = a (.wire 30 3) * a (.virt 5721) := by
  have c24204 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24205 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24206 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_7
  simp only [← c24204, ← c24205, ← c24206] at e_381_7
  have hr := e_381_7
  linear_combination hr

theorem publicBatchWrapper86_f7271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 35) = a (.wire 30 3) * a (.virt 5722) := by
  have c24207 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24208 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24209 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_8
  simp only [← c24207, ← c24208, ← c24209] at e_381_8
  have hr := e_381_8
  linear_combination hr

theorem publicBatchWrapper86_f7272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 39) = a (.wire 30 3) * a (.virt 5723) := by
  have c24210 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24211 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24212 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_9
  simp only [← c24210, ← c24211, ← c24212] at e_381_9
  have hr := e_381_9
  linear_combination hr

theorem publicBatchWrapper86_f7273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 43) = a (.wire 30 3) * a (.virt 5724) := by
  have c24213 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24214 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24215 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_10
  simp only [← c24213, ← c24214, ← c24215] at e_381_10
  have hr := e_381_10
  linear_combination hr

theorem publicBatchWrapper86_f7274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 47) = a (.wire 30 3) * a (.virt 5725) := by
  have c24216 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24217 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24218 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_11
  simp only [← c24216, ← c24217, ← c24218] at e_381_11
  have hr := e_381_11
  linear_combination hr

theorem publicBatchWrapper86_f7275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 51) = a (.wire 30 3) * a (.virt 5726) := by
  have c24219 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24220 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24221 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_12
  simp only [← c24219, ← c24220, ← c24221] at e_381_12
  have hr := e_381_12
  linear_combination hr

theorem publicBatchWrapper86_f7276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 55) = a (.wire 30 3) * a (.virt 5727) := by
  have c24222 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24223 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24224 := (publicBatchWrapper86_copies757 a h).1
  have e_381_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_13
  simp only [← c24222, ← c24223, ← c24224] at e_381_13
  have hr := e_381_13
  linear_combination hr

theorem publicBatchWrapper86_f7277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 59) = a (.wire 30 3) * a (.virt 5728) := by
  have c24225 := (publicBatchWrapper86_copies757 a h).2.1
  have c24226 := (publicBatchWrapper86_copies757 a h).2.2.1
  have c24227 := (publicBatchWrapper86_copies757 a h).2.2.2.1
  have e_381_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_14
  simp only [← c24225, ← c24226, ← c24227] at e_381_14
  have hr := e_381_14
  linear_combination hr

theorem publicBatchWrapper86_f7278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 63) = a (.wire 30 3) * a (.virt 5729) := by
  have c24228 := (publicBatchWrapper86_copies757 a h).2.2.2.2.1
  have c24229 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.1
  have c24230 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.1
  have e_381_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_15
  simp only [← c24228, ← c24229, ← c24230] at e_381_15
  have hr := e_381_15
  linear_combination hr

theorem publicBatchWrapper86_f7279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 67) = a (.wire 30 3) * a (.virt 5730) := by
  have c24231 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.1
  have c24232 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.1
  have c24233 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.1
  have e_381_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_16
  simp only [← c24231, ← c24232, ← c24233] at e_381_16
  have hr := e_381_16
  linear_combination hr

theorem publicBatchWrapper86_f7280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 71) = a (.wire 30 3) * a (.virt 5731) := by
  have c24234 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24235 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24236 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_17
  simp only [← c24234, ← c24235, ← c24236] at e_381_17
  have hr := e_381_17
  linear_combination hr

theorem publicBatchWrapper86_f7281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 75) = a (.wire 30 3) * a (.virt 5732) := by
  have c24237 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24238 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24239 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_18
  simp only [← c24237, ← c24238, ← c24239] at e_381_18
  have hr := e_381_18
  linear_combination hr

theorem publicBatchWrapper86_f7282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 79) = a (.wire 30 3) * a (.virt 5733) := by
  have c24240 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24241 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24242 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_19
  simp only [← c24240, ← c24241, ← c24242] at e_381_19
  have hr := e_381_19
  linear_combination hr

theorem publicBatchWrapper86_f7283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 3) = a (.wire 30 3) * a (.virt 5734) := by
  have c24243 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24244 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24245 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_0
  simp only [← c24243, ← c24244, ← c24245] at e_382_0
  have hr := e_382_0
  linear_combination hr

theorem publicBatchWrapper86_f7284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 7) = a (.wire 30 3) * a (.virt 5735) := by
  have c24246 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24247 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24248 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_1
  simp only [← c24246, ← c24247, ← c24248] at e_382_1
  have hr := e_382_1
  linear_combination hr

theorem publicBatchWrapper86_f7285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 11) = a (.wire 30 3) * a (.virt 5736) := by
  have c24249 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24250 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24251 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_2
  simp only [← c24249, ← c24250, ← c24251] at e_382_2
  have hr := e_382_2
  linear_combination hr

theorem publicBatchWrapper86_f7286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 15) = a (.wire 30 3) * a (.virt 5737) := by
  have c24252 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24253 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24254 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_3
  simp only [← c24252, ← c24253, ← c24254] at e_382_3
  have hr := e_382_3
  linear_combination hr

theorem publicBatchWrapper86_f7287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 19) = a (.wire 30 3) * a (.virt 5738) := by
  have c24255 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24256 := (publicBatchWrapper86_copies758 a h).1
  have c24257 := (publicBatchWrapper86_copies758 a h).2.1
  have e_382_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_4
  simp only [← c24255, ← c24256, ← c24257] at e_382_4
  have hr := e_382_4
  linear_combination hr

theorem publicBatchWrapper86_f7288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 23) = a (.wire 30 3) * a (.virt 5739) := by
  have c24258 := (publicBatchWrapper86_copies758 a h).2.2.1
  have c24259 := (publicBatchWrapper86_copies758 a h).2.2.2.1
  have c24260 := (publicBatchWrapper86_copies758 a h).2.2.2.2.1
  have e_382_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_5
  simp only [← c24258, ← c24259, ← c24260] at e_382_5
  have hr := e_382_5
  linear_combination hr

theorem publicBatchWrapper86_f7289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 27) = a (.wire 30 3) * a (.virt 5740) := by
  have c24261 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.1
  have c24262 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.1
  have c24263 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.1
  have e_382_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_6
  simp only [← c24261, ← c24262, ← c24263] at e_382_6
  have hr := e_382_6
  linear_combination hr

theorem publicBatchWrapper86_f7290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 31) = a (.wire 30 3) * a (.virt 5741) := by
  have c24264 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.1
  have c24265 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.1
  have c24266 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_382_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_7
  simp only [← c24264, ← c24265, ← c24266] at e_382_7
  have hr := e_382_7
  linear_combination hr

theorem publicBatchWrapper86_f7291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 35) = a (.wire 30 3) * a (.virt 5742) := by
  have c24267 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24268 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24269 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_8
  simp only [← c24267, ← c24268, ← c24269] at e_382_8
  have hr := e_382_8
  linear_combination hr

theorem publicBatchWrapper86_f7292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 39) = a (.wire 30 3) * a (.virt 5743) := by
  have c24270 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24271 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24272 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_9
  simp only [← c24270, ← c24271, ← c24272] at e_382_9
  have hr := e_382_9
  linear_combination hr

theorem publicBatchWrapper86_f7293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 43) = a (.wire 30 3) * a (.virt 5744) := by
  have c24273 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24274 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24275 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_10
  simp only [← c24273, ← c24274, ← c24275] at e_382_10
  have hr := e_382_10
  linear_combination hr

theorem publicBatchWrapper86_f7294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 47) = a (.wire 30 3) * a (.virt 5745) := by
  have c24276 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24277 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24278 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_11
  simp only [← c24276, ← c24277, ← c24278] at e_382_11
  have hr := e_382_11
  linear_combination hr

theorem publicBatchWrapper86_f7295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 51) = a (.wire 30 3) * a (.virt 5746) := by
  have c24279 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24280 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24281 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_12
  simp only [← c24279, ← c24280, ← c24281] at e_382_12
  have hr := e_382_12
  linear_combination hr

theorem publicBatchWrapper86_f7296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 55) = a (.wire 30 3) * a (.virt 5747) := by
  have c24282 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24283 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24284 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_13
  simp only [← c24282, ← c24283, ← c24284] at e_382_13
  have hr := e_382_13
  linear_combination hr

theorem publicBatchWrapper86_f7297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 59) = a (.wire 30 3) * a (.virt 5748) := by
  have c24285 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24286 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24287 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_382_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_14
  simp only [← c24285, ← c24286, ← c24287] at e_382_14
  have hr := e_382_14
  linear_combination hr

theorem publicBatchWrapper86_f7298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 63) = a (.wire 30 3) * a (.virt 5749) := by
  have c24288 := (publicBatchWrapper86_copies759 a h).1
  have c24289 := (publicBatchWrapper86_copies759 a h).2.1
  have c24290 := (publicBatchWrapper86_copies759 a h).2.2.1
  have e_382_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_15
  simp only [← c24288, ← c24289, ← c24290] at e_382_15
  have hr := e_382_15
  linear_combination hr

theorem publicBatchWrapper86_f7299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 67) = a (.wire 30 3) * a (.virt 5750) := by
  have c24291 := (publicBatchWrapper86_copies759 a h).2.2.2.1
  have c24292 := (publicBatchWrapper86_copies759 a h).2.2.2.2.1
  have c24293 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.1
  have e_382_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_16
  simp only [← c24291, ← c24292, ← c24293] at e_382_16
  have hr := e_382_16
  linear_combination hr

theorem publicBatchWrapper86_f7300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 71) = a (.wire 30 3) * a (.virt 5751) := by
  have c24294 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.1
  have c24295 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.1
  have c24296 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.1
  have e_382_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_17
  simp only [← c24294, ← c24295, ← c24296] at e_382_17
  have hr := e_382_17
  linear_combination hr

theorem publicBatchWrapper86_f7301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 75) = a (.wire 30 3) * a (.virt 5752) := by
  have c24297 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.1
  have c24298 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24299 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_18
  simp only [← c24297, ← c24298, ← c24299] at e_382_18
  have hr := e_382_18
  linear_combination hr

theorem publicBatchWrapper86_f7302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 79) = a (.wire 30 3) * a (.virt 5753) := by
  have c24300 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24301 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24302 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_19
  simp only [← c24300, ← c24301, ← c24302] at e_382_19
  have hr := e_382_19
  linear_combination hr

theorem publicBatchWrapper86_f7303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 3) = a (.wire 30 3) * a (.virt 5754) := by
  have c24303 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24304 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24305 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_0
  simp only [← c24303, ← c24304, ← c24305] at e_383_0
  have hr := e_383_0
  linear_combination hr

theorem publicBatchWrapper86_f7304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 7) = a (.wire 30 3) * a (.virt 5755) := by
  have c24306 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24307 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24308 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_1
  simp only [← c24306, ← c24307, ← c24308] at e_383_1
  have hr := e_383_1
  linear_combination hr

theorem publicBatchWrapper86_f7305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 11) = a (.wire 30 3) * a (.virt 5756) := by
  have c24309 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24310 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24311 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_2
  simp only [← c24309, ← c24310, ← c24311] at e_383_2
  have hr := e_383_2
  linear_combination hr

theorem publicBatchWrapper86_f7306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 15) = a (.wire 30 3) * a (.virt 5757) := by
  have c24312 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24313 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24314 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_3
  simp only [← c24312, ← c24313, ← c24314] at e_383_3
  have hr := e_383_3
  linear_combination hr

theorem publicBatchWrapper86_f7307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 19) = a (.wire 30 3) * a (.virt 5758) := by
  have c24315 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24316 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24317 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_4
  simp only [← c24315, ← c24316, ← c24317] at e_383_4
  have hr := e_383_4
  linear_combination hr

theorem publicBatchWrapper86_f7308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 23) = a (.wire 30 3) * a (.virt 5759) := by
  have c24318 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24319 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24320 := (publicBatchWrapper86_copies760 a h).1
  have e_383_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_5
  simp only [← c24318, ← c24319, ← c24320] at e_383_5
  have hr := e_383_5
  linear_combination hr

theorem publicBatchWrapper86_f7309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 27) = a (.wire 30 3) * a (.virt 5760) := by
  have c24321 := (publicBatchWrapper86_copies760 a h).2.1
  have c24322 := (publicBatchWrapper86_copies760 a h).2.2.1
  have c24323 := (publicBatchWrapper86_copies760 a h).2.2.2.1
  have e_383_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_6
  simp only [← c24321, ← c24322, ← c24323] at e_383_6
  have hr := e_383_6
  linear_combination hr

theorem publicBatchWrapper86_f7310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 31) = a (.wire 30 3) * a (.virt 5761) := by
  have c24324 := (publicBatchWrapper86_copies760 a h).2.2.2.2.1
  have c24325 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.1
  have c24326 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.1
  have e_383_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_7
  simp only [← c24324, ← c24325, ← c24326] at e_383_7
  have hr := e_383_7
  linear_combination hr

theorem publicBatchWrapper86_f7311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 35) = a (.wire 30 3) * a (.virt 5762) := by
  have c24327 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.1
  have c24328 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.1
  have c24329 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.1
  have e_383_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_8
  simp only [← c24327, ← c24328, ← c24329] at e_383_8
  have hr := e_383_8
  linear_combination hr

theorem publicBatchWrapper86_f7312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 39) = a (.wire 30 3) * a (.virt 5763) := by
  have c24330 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24331 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24332 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_9
  simp only [← c24330, ← c24331, ← c24332] at e_383_9
  have hr := e_383_9
  linear_combination hr

theorem publicBatchWrapper86_f7313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 43) = a (.wire 30 3) * a (.virt 5764) := by
  have c24333 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24334 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24335 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_10
  simp only [← c24333, ← c24334, ← c24335] at e_383_10
  have hr := e_383_10
  linear_combination hr

theorem publicBatchWrapper86_f7314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 47) = a (.wire 30 3) * a (.virt 5765) := by
  have c24336 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24337 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24338 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_11
  simp only [← c24336, ← c24337, ← c24338] at e_383_11
  have hr := e_383_11
  linear_combination hr

theorem publicBatchWrapper86_f7315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 51) = a (.wire 30 3) * a (.virt 5766) := by
  have c24339 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24340 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24341 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_12
  simp only [← c24339, ← c24340, ← c24341] at e_383_12
  have hr := e_383_12
  linear_combination hr

theorem publicBatchWrapper86_f7316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 55) = a (.wire 30 3) * a (.virt 5767) := by
  have c24342 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24343 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24344 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_13
  simp only [← c24342, ← c24343, ← c24344] at e_383_13
  have hr := e_383_13
  linear_combination hr

theorem publicBatchWrapper86_f7317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 59) = a (.wire 30 3) * a (.virt 5768) := by
  have c24345 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24346 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24347 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_14
  simp only [← c24345, ← c24346, ← c24347] at e_383_14
  have hr := e_383_14
  linear_combination hr

theorem publicBatchWrapper86_f7318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 63) = a (.wire 30 3) * a (.virt 5769) := by
  have c24348 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24349 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24350 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_15
  simp only [← c24348, ← c24349, ← c24350] at e_383_15
  have hr := e_383_15
  linear_combination hr

theorem publicBatchWrapper86_f7319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 67) = a (.wire 30 39) * a (.virt 5810) := by
  have c24351 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24352 := (publicBatchWrapper86_copies761 a h).1
  have c24353 := (publicBatchWrapper86_copies761 a h).2.1
  have e_383_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_16
  simp only [← c24351, ← c24352, ← c24353] at e_383_16
  have hr := e_383_16
  linear_combination hr

theorem publicBatchWrapper86_f7320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 71) = a (.wire 30 39) * a (.virt 5811) := by
  have c24354 := (publicBatchWrapper86_copies761 a h).2.2.1
  have c24355 := (publicBatchWrapper86_copies761 a h).2.2.2.1
  have c24356 := (publicBatchWrapper86_copies761 a h).2.2.2.2.1
  have e_383_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_17
  simp only [← c24354, ← c24355, ← c24356] at e_383_17
  have hr := e_383_17
  linear_combination hr

theorem publicBatchWrapper86_f7321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 75) = a (.wire 30 39) * a (.virt 5812) := by
  have c24357 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.1
  have c24358 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.1
  have c24359 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.1
  have e_383_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_18
  simp only [← c24357, ← c24358, ← c24359] at e_383_18
  have hr := e_383_18
  linear_combination hr

theorem publicBatchWrapper86_f7322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 79) = a (.wire 30 39) * a (.virt 5813) := by
  have c24360 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.1
  have c24361 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.1
  have c24362 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_383_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_19
  simp only [← c24360, ← c24361, ← c24362] at e_383_19
  have hr := e_383_19
  linear_combination hr

theorem publicBatchWrapper86_f7323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 3) = a (.wire 30 39) * a (.virt 5814) := by
  have c24363 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24364 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24365 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_0
  simp only [← c24363, ← c24364, ← c24365] at e_384_0
  have hr := e_384_0
  linear_combination hr

theorem publicBatchWrapper86_f7324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 7) = a (.wire 30 39) * a (.virt 5815) := by
  have c24366 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24367 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24368 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_1
  simp only [← c24366, ← c24367, ← c24368] at e_384_1
  have hr := e_384_1
  linear_combination hr

theorem publicBatchWrapper86_f7325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 11) = a (.wire 30 39) * a (.virt 5816) := by
  have c24369 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24370 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24371 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_2
  simp only [← c24369, ← c24370, ← c24371] at e_384_2
  have hr := e_384_2
  linear_combination hr

theorem publicBatchWrapper86_f7326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 15) = a (.wire 30 39) * a (.virt 5817) := by
  have c24372 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24373 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24374 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_3
  simp only [← c24372, ← c24373, ← c24374] at e_384_3
  have hr := e_384_3
  linear_combination hr

theorem publicBatchWrapper86_f7327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 19) = a (.wire 30 39) * a (.virt 5818) := by
  have c24375 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24376 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24377 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_4
  simp only [← c24375, ← c24376, ← c24377] at e_384_4
  have hr := e_384_4
  linear_combination hr

theorem publicBatchWrapper86_f7328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 23) = a (.wire 30 39) * a (.virt 5819) := by
  have c24378 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24379 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24380 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_5
  simp only [← c24378, ← c24379, ← c24380] at e_384_5
  have hr := e_384_5
  linear_combination hr

theorem publicBatchWrapper86_f7329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 27) = a (.wire 30 39) * a (.virt 5820) := by
  have c24381 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24382 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24383 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_384_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_6
  simp only [← c24381, ← c24382, ← c24383] at e_384_6
  have hr := e_384_6
  linear_combination hr

theorem publicBatchWrapper86_f7330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 31) = a (.wire 30 39) * a (.virt 5821) := by
  have c24384 := (publicBatchWrapper86_copies762 a h).1
  have c24385 := (publicBatchWrapper86_copies762 a h).2.1
  have c24386 := (publicBatchWrapper86_copies762 a h).2.2.1
  have e_384_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_7
  simp only [← c24384, ← c24385, ← c24386] at e_384_7
  have hr := e_384_7
  linear_combination hr

theorem publicBatchWrapper86_f7331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 35) = a (.wire 30 39) * a (.virt 5822) := by
  have c24387 := (publicBatchWrapper86_copies762 a h).2.2.2.1
  have c24388 := (publicBatchWrapper86_copies762 a h).2.2.2.2.1
  have c24389 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.1
  have e_384_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_8
  simp only [← c24387, ← c24388, ← c24389] at e_384_8
  have hr := e_384_8
  linear_combination hr

theorem publicBatchWrapper86_f7332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 39) = a (.wire 30 39) * a (.virt 5823) := by
  have c24390 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.1
  have c24391 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.1
  have c24392 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.1
  have e_384_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_9
  simp only [← c24390, ← c24391, ← c24392] at e_384_9
  have hr := e_384_9
  linear_combination hr

theorem publicBatchWrapper86_f7333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 43) = a (.wire 30 39) * a (.virt 5824) := by
  have c24393 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.1
  have c24394 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24395 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_10
  simp only [← c24393, ← c24394, ← c24395] at e_384_10
  have hr := e_384_10
  linear_combination hr

theorem publicBatchWrapper86_f7334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 47) = a (.wire 30 39) * a (.virt 5825) := by
  have c24396 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24397 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24398 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_11
  simp only [← c24396, ← c24397, ← c24398] at e_384_11
  have hr := e_384_11
  linear_combination hr

theorem publicBatchWrapper86_f7335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 51) = a (.wire 30 39) * a (.virt 5826) := by
  have c24399 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24400 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24401 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_12
  simp only [← c24399, ← c24400, ← c24401] at e_384_12
  have hr := e_384_12
  linear_combination hr

theorem publicBatchWrapper86_f7336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 55) = a (.wire 30 39) * a (.virt 5827) := by
  have c24402 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24403 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24404 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_13
  simp only [← c24402, ← c24403, ← c24404] at e_384_13
  have hr := e_384_13
  linear_combination hr

theorem publicBatchWrapper86_f7337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 59) = a (.wire 30 39) * a (.virt 5828) := by
  have c24405 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24406 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24407 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_14
  simp only [← c24405, ← c24406, ← c24407] at e_384_14
  have hr := e_384_14
  linear_combination hr

theorem publicBatchWrapper86_f7338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 63) = a (.wire 30 39) * a (.virt 5829) := by
  have c24408 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24409 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24410 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_15
  simp only [← c24408, ← c24409, ← c24410] at e_384_15
  have hr := e_384_15
  linear_combination hr

theorem publicBatchWrapper86_f7339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 67) = a (.wire 30 39) * a (.virt 5830) := by
  have c24411 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24412 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24413 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_16
  simp only [← c24411, ← c24412, ← c24413] at e_384_16
  have hr := e_384_16
  linear_combination hr

theorem publicBatchWrapper86_f7340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 71) = a (.wire 30 39) * a (.virt 5831) := by
  have c24414 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24415 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24416 := (publicBatchWrapper86_copies763 a h).1
  have e_384_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_17
  simp only [← c24414, ← c24415, ← c24416] at e_384_17
  have hr := e_384_17
  linear_combination hr

theorem publicBatchWrapper86_f7341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 75) = a (.wire 30 39) * a (.virt 5832) := by
  have c24417 := (publicBatchWrapper86_copies763 a h).2.1
  have c24418 := (publicBatchWrapper86_copies763 a h).2.2.1
  have c24419 := (publicBatchWrapper86_copies763 a h).2.2.2.1
  have e_384_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_18
  simp only [← c24417, ← c24418, ← c24419] at e_384_18
  have hr := e_384_18
  linear_combination hr

theorem publicBatchWrapper86_f7342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 79) = a (.wire 30 39) * a (.virt 5833) := by
  have c24420 := (publicBatchWrapper86_copies763 a h).2.2.2.2.1
  have c24421 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.1
  have c24422 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.1
  have e_384_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_19
  simp only [← c24420, ← c24421, ← c24422] at e_384_19
  have hr := e_384_19
  linear_combination hr

theorem publicBatchWrapper86_f7343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 3) = a (.wire 30 39) * a (.virt 5834) := by
  have c24423 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.1
  have c24424 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.1
  have c24425 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.1
  have e_385_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_0
  simp only [← c24423, ← c24424, ← c24425] at e_385_0
  have hr := e_385_0
  linear_combination hr

theorem publicBatchWrapper86_f7344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 7) = a (.wire 30 39) * a (.virt 5835) := by
  have c24426 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24427 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24428 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_1
  simp only [← c24426, ← c24427, ← c24428] at e_385_1
  have hr := e_385_1
  linear_combination hr

theorem publicBatchWrapper86_f7345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 11) = a (.wire 30 39) * a (.virt 5836) := by
  have c24429 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24430 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24431 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_2
  simp only [← c24429, ← c24430, ← c24431] at e_385_2
  have hr := e_385_2
  linear_combination hr

theorem publicBatchWrapper86_f7346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 15) = a (.wire 30 39) * a (.virt 5837) := by
  have c24432 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24433 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24434 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_3
  simp only [← c24432, ← c24433, ← c24434] at e_385_3
  have hr := e_385_3
  linear_combination hr

theorem publicBatchWrapper86_f7347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 19) = a (.wire 30 39) * a (.virt 5838) := by
  have c24435 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24436 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24437 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_4
  simp only [← c24435, ← c24436, ← c24437] at e_385_4
  have hr := e_385_4
  linear_combination hr

theorem publicBatchWrapper86_f7348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 23) = a (.wire 30 39) * a (.virt 5839) := by
  have c24438 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24439 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24440 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_5
  simp only [← c24438, ← c24439, ← c24440] at e_385_5
  have hr := e_385_5
  linear_combination hr

theorem publicBatchWrapper86_f7349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 27) = a (.wire 30 39) * a (.virt 5840) := by
  have c24441 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24442 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24443 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_6
  simp only [← c24441, ← c24442, ← c24443] at e_385_6
  have hr := e_385_6
  linear_combination hr

theorem publicBatchWrapper86_f7350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 31) = a (.wire 30 39) * a (.virt 5841) := by
  have c24444 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24445 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24446 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_7
  simp only [← c24444, ← c24445, ← c24446] at e_385_7
  have hr := e_385_7
  linear_combination hr

theorem publicBatchWrapper86_f7351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 35) = a (.wire 30 39) * a (.virt 5842) := by
  have c24447 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24448 := (publicBatchWrapper86_copies764 a h).1
  have c24449 := (publicBatchWrapper86_copies764 a h).2.1
  have e_385_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_8
  simp only [← c24447, ← c24448, ← c24449] at e_385_8
  have hr := e_385_8
  linear_combination hr

theorem publicBatchWrapper86_f7352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 39) = a (.wire 30 39) * a (.virt 5843) := by
  have c24450 := (publicBatchWrapper86_copies764 a h).2.2.1
  have c24451 := (publicBatchWrapper86_copies764 a h).2.2.2.1
  have c24452 := (publicBatchWrapper86_copies764 a h).2.2.2.2.1
  have e_385_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_9
  simp only [← c24450, ← c24451, ← c24452] at e_385_9
  have hr := e_385_9
  linear_combination hr

theorem publicBatchWrapper86_f7353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 43) = a (.wire 30 39) * a (.virt 5844) := by
  have c24453 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.1
  have c24454 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.1
  have c24455 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.1
  have e_385_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_10
  simp only [← c24453, ← c24454, ← c24455] at e_385_10
  have hr := e_385_10
  linear_combination hr

theorem publicBatchWrapper86_f7354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 47) = a (.wire 30 39) * a (.virt 5845) := by
  have c24456 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.1
  have c24457 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.1
  have c24458 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_385_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_11
  simp only [← c24456, ← c24457, ← c24458] at e_385_11
  have hr := e_385_11
  linear_combination hr

theorem publicBatchWrapper86_f7355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 51) = a (.wire 30 39) * a (.virt 5846) := by
  have c24459 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24460 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24461 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_12
  simp only [← c24459, ← c24460, ← c24461] at e_385_12
  have hr := e_385_12
  linear_combination hr

theorem publicBatchWrapper86_f7356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 55) = a (.wire 30 39) * a (.virt 5847) := by
  have c24462 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24463 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24464 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_13
  simp only [← c24462, ← c24463, ← c24464] at e_385_13
  have hr := e_385_13
  linear_combination hr

theorem publicBatchWrapper86_f7357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 59) = a (.wire 30 39) * a (.virt 5848) := by
  have c24465 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24466 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24467 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_14
  simp only [← c24465, ← c24466, ← c24467] at e_385_14
  have hr := e_385_14
  linear_combination hr

theorem publicBatchWrapper86_f7358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 63) = a (.wire 30 39) * a (.virt 5849) := by
  have c24468 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24469 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24470 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_15
  simp only [← c24468, ← c24469, ← c24470] at e_385_15
  have hr := e_385_15
  linear_combination hr

theorem publicBatchWrapper86_f7359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 67) = a (.wire 30 39) * a (.virt 5850) := by
  have c24471 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24472 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24473 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_16
  simp only [← c24471, ← c24472, ← c24473] at e_385_16
  have hr := e_385_16
  linear_combination hr

theorem publicBatchWrapper86_f7360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 71) = a (.wire 30 39) * a (.virt 5851) := by
  have c24474 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24475 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24476 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_17
  simp only [← c24474, ← c24475, ← c24476] at e_385_17
  have hr := e_385_17
  linear_combination hr

theorem publicBatchWrapper86_f7361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 75) = a (.wire 30 39) * a (.virt 5852) := by
  have c24477 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24478 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24479 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_385_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_18
  simp only [← c24477, ← c24478, ← c24479] at e_385_18
  have hr := e_385_18
  linear_combination hr

theorem publicBatchWrapper86_f7362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 79) = a (.wire 30 39) * a (.virt 5853) := by
  have c24480 := (publicBatchWrapper86_copies765 a h).1
  have c24481 := (publicBatchWrapper86_copies765 a h).2.1
  have c24482 := (publicBatchWrapper86_copies765 a h).2.2.1
  have e_385_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_19
  simp only [← c24480, ← c24481, ← c24482] at e_385_19
  have hr := e_385_19
  linear_combination hr

theorem publicBatchWrapper86_f7363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 3) = a (.wire 30 39) * a (.virt 5854) := by
  have c24483 := (publicBatchWrapper86_copies765 a h).2.2.2.1
  have c24484 := (publicBatchWrapper86_copies765 a h).2.2.2.2.1
  have c24485 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.1
  have e_386_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_0
  simp only [← c24483, ← c24484, ← c24485] at e_386_0
  have hr := e_386_0
  linear_combination hr

theorem publicBatchWrapper86_f7364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 7) = a (.wire 30 39) * a (.virt 5855) := by
  have c24486 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.1
  have c24487 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.1
  have c24488 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.1
  have e_386_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_1
  simp only [← c24486, ← c24487, ← c24488] at e_386_1
  have hr := e_386_1
  linear_combination hr

theorem publicBatchWrapper86_f7365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 11) = a (.wire 30 39) * a (.virt 5856) := by
  have c24489 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.1
  have c24490 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24491 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_2
  simp only [← c24489, ← c24490, ← c24491] at e_386_2
  have hr := e_386_2
  linear_combination hr

theorem publicBatchWrapper86_f7366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 15) = a (.wire 30 39) * a (.virt 5857) := by
  have c24492 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24493 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24494 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_3
  simp only [← c24492, ← c24493, ← c24494] at e_386_3
  have hr := e_386_3
  linear_combination hr

theorem publicBatchWrapper86_f7367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 19) = a (.wire 30 39) * a (.virt 5858) := by
  have c24495 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24496 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24497 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_4
  simp only [← c24495, ← c24496, ← c24497] at e_386_4
  have hr := e_386_4
  linear_combination hr

theorem publicBatchWrapper86_f7368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 23) = a (.wire 30 39) * a (.virt 5859) := by
  have c24498 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24499 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24500 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_5
  simp only [← c24498, ← c24499, ← c24500] at e_386_5
  have hr := e_386_5
  linear_combination hr

theorem publicBatchWrapper86_f7369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 27) = a (.wire 30 39) * a (.virt 5860) := by
  have c24501 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24502 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24503 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_6
  simp only [← c24501, ← c24502, ← c24503] at e_386_6
  have hr := e_386_6
  linear_combination hr

theorem publicBatchWrapper86_f7370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 31) = a (.wire 30 39) * a (.virt 5861) := by
  have c24504 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24505 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24506 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_7
  simp only [← c24504, ← c24505, ← c24506] at e_386_7
  have hr := e_386_7
  linear_combination hr

theorem publicBatchWrapper86_f7371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 35) = a (.wire 30 39) * a (.virt 5862) := by
  have c24507 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24508 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24509 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_8
  simp only [← c24507, ← c24508, ← c24509] at e_386_8
  have hr := e_386_8
  linear_combination hr

theorem publicBatchWrapper86_f7372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 39) = a (.wire 30 39) * a (.virt 5863) := by
  have c24510 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24511 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24512 := (publicBatchWrapper86_copies766 a h).1
  have e_386_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_9
  simp only [← c24510, ← c24511, ← c24512] at e_386_9
  have hr := e_386_9
  linear_combination hr

theorem publicBatchWrapper86_f7373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 43) = a (.wire 30 39) * a (.virt 5864) := by
  have c24513 := (publicBatchWrapper86_copies766 a h).2.1
  have c24514 := (publicBatchWrapper86_copies766 a h).2.2.1
  have c24515 := (publicBatchWrapper86_copies766 a h).2.2.2.1
  have e_386_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_10
  simp only [← c24513, ← c24514, ← c24515] at e_386_10
  have hr := e_386_10
  linear_combination hr

theorem publicBatchWrapper86_f7374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 47) = a (.wire 30 39) * a (.virt 5865) := by
  have c24516 := (publicBatchWrapper86_copies766 a h).2.2.2.2.1
  have c24517 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.1
  have c24518 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.1
  have e_386_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_11
  simp only [← c24516, ← c24517, ← c24518] at e_386_11
  have hr := e_386_11
  linear_combination hr

theorem publicBatchWrapper86_f7375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 51) = a (.wire 30 39) * a (.virt 5866) := by
  have c24519 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.1
  have c24520 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.1
  have c24521 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.1
  have e_386_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_12
  simp only [← c24519, ← c24520, ← c24521] at e_386_12
  have hr := e_386_12
  linear_combination hr

theorem publicBatchWrapper86_f7376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 55) = a (.wire 30 39) * a (.virt 5867) := by
  have c24522 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24523 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24524 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_13
  simp only [← c24522, ← c24523, ← c24524] at e_386_13
  have hr := e_386_13
  linear_combination hr

theorem publicBatchWrapper86_f7377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 59) = a (.wire 30 39) * a (.virt 5868) := by
  have c24525 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24526 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24527 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_14
  simp only [← c24525, ← c24526, ← c24527] at e_386_14
  have hr := e_386_14
  linear_combination hr

theorem publicBatchWrapper86_f7378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 63) = a (.wire 30 39) * a (.virt 5869) := by
  have c24528 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24529 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24530 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_15
  simp only [← c24528, ← c24529, ← c24530] at e_386_15
  have hr := e_386_15
  linear_combination hr

theorem publicBatchWrapper86_f7379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 67) = a (.wire 30 39) * a (.virt 5870) := by
  have c24531 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24532 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24533 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_16
  simp only [← c24531, ← c24532, ← c24533] at e_386_16
  have hr := e_386_16
  linear_combination hr

theorem publicBatchWrapper86_f7380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 71) = a (.wire 30 39) * a (.virt 5871) := by
  have c24534 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24535 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24536 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_17
  simp only [← c24534, ← c24535, ← c24536] at e_386_17
  have hr := e_386_17
  linear_combination hr

theorem publicBatchWrapper86_f7381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 75) = a (.wire 30 39) * a (.virt 5872) := by
  have c24537 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24538 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24539 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_18
  simp only [← c24537, ← c24538, ← c24539] at e_386_18
  have hr := e_386_18
  linear_combination hr

theorem publicBatchWrapper86_f7382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 79) = a (.wire 30 39) * a (.virt 5873) := by
  have c24540 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24541 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24542 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_19
  simp only [← c24540, ← c24541, ← c24542] at e_386_19
  have hr := e_386_19
  linear_combination hr

theorem publicBatchWrapper86_f7383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 3) = a (.wire 30 39) * a (.virt 5874) := by
  have c24543 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24544 := (publicBatchWrapper86_copies767 a h).1
  have c24545 := (publicBatchWrapper86_copies767 a h).2.1
  have e_387_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_0
  simp only [← c24543, ← c24544, ← c24545] at e_387_0
  have hr := e_387_0
  linear_combination hr

theorem publicBatchWrapper86_f7384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 7) = a (.wire 30 39) * a (.virt 5875) := by
  have c24546 := (publicBatchWrapper86_copies767 a h).2.2.1
  have c24547 := (publicBatchWrapper86_copies767 a h).2.2.2.1
  have c24548 := (publicBatchWrapper86_copies767 a h).2.2.2.2.1
  have e_387_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_1
  simp only [← c24546, ← c24547, ← c24548] at e_387_1
  have hr := e_387_1
  linear_combination hr

theorem publicBatchWrapper86_f7385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 11) = a (.wire 30 39) * a (.virt 5876) := by
  have c24549 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.1
  have c24550 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.1
  have c24551 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.1
  have e_387_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_2
  simp only [← c24549, ← c24550, ← c24551] at e_387_2
  have hr := e_387_2
  linear_combination hr

theorem publicBatchWrapper86_f7386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 15) = a (.wire 30 39) * a (.virt 5877) := by
  have c24552 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.1
  have c24553 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.1
  have c24554 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_387_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_3
  simp only [← c24552, ← c24553, ← c24554] at e_387_3
  have hr := e_387_3
  linear_combination hr

theorem publicBatchWrapper86_f7387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 19) = a (.wire 30 39) * a (.virt 5878) := by
  have c24555 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24556 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24557 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_4
  simp only [← c24555, ← c24556, ← c24557] at e_387_4
  have hr := e_387_4
  linear_combination hr

theorem publicBatchWrapper86_f7388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 23) = a (.wire 30 39) * a (.virt 5879) := by
  have c24558 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24559 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24560 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_5
  simp only [← c24558, ← c24559, ← c24560] at e_387_5
  have hr := e_387_5
  linear_combination hr

theorem publicBatchWrapper86_f7389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 27) = a (.wire 30 39) * a (.virt 5880) := by
  have c24561 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24562 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24563 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_6
  simp only [← c24561, ← c24562, ← c24563] at e_387_6
  have hr := e_387_6
  linear_combination hr

theorem publicBatchWrapper86_f7390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 31) = a (.wire 30 39) * a (.virt 5881) := by
  have c24564 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24565 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24566 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_7
  simp only [← c24564, ← c24565, ← c24566] at e_387_7
  have hr := e_387_7
  linear_combination hr

theorem publicBatchWrapper86_f7391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 35) = a (.wire 30 39) * a (.virt 5882) := by
  have c24567 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24568 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24569 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_8
  simp only [← c24567, ← c24568, ← c24569] at e_387_8
  have hr := e_387_8
  linear_combination hr

theorem publicBatchWrapper86_f7392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 39) = a (.wire 30 39) * a (.virt 5883) := by
  have c24570 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24571 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24572 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_9
  simp only [← c24570, ← c24571, ← c24572] at e_387_9
  have hr := e_387_9
  linear_combination hr

theorem publicBatchWrapper86_f7393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 43) = a (.wire 30 39) * a (.virt 5884) := by
  have c24573 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24574 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24575 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_387_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_10
  simp only [← c24573, ← c24574, ← c24575] at e_387_10
  have hr := e_387_10
  linear_combination hr

theorem publicBatchWrapper86_f7394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 47) = a (.wire 30 39) * a (.virt 5885) := by
  have c24576 := (publicBatchWrapper86_copies768 a h).1
  have c24577 := (publicBatchWrapper86_copies768 a h).2.1
  have c24578 := (publicBatchWrapper86_copies768 a h).2.2.1
  have e_387_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_11
  simp only [← c24576, ← c24577, ← c24578] at e_387_11
  have hr := e_387_11
  linear_combination hr

theorem publicBatchWrapper86_f7395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 51) = a (.wire 30 39) * a (.virt 5886) := by
  have c24579 := (publicBatchWrapper86_copies768 a h).2.2.2.1
  have c24580 := (publicBatchWrapper86_copies768 a h).2.2.2.2.1
  have c24581 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.1
  have e_387_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_12
  simp only [← c24579, ← c24580, ← c24581] at e_387_12
  have hr := e_387_12
  linear_combination hr

theorem publicBatchWrapper86_f7396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 55) = a (.wire 30 39) * a (.virt 5887) := by
  have c24582 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.1
  have c24583 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.1
  have c24584 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.1
  have e_387_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_13
  simp only [← c24582, ← c24583, ← c24584] at e_387_13
  have hr := e_387_13
  linear_combination hr

theorem publicBatchWrapper86_f7397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 59) = a (.wire 30 39) * a (.virt 5888) := by
  have c24585 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.1
  have c24586 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24587 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_14
  simp only [← c24585, ← c24586, ← c24587] at e_387_14
  have hr := e_387_14
  linear_combination hr

theorem publicBatchWrapper86_f7398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 63) = a (.wire 30 39) * a (.virt 5889) := by
  have c24588 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24589 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24590 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_15
  simp only [← c24588, ← c24589, ← c24590] at e_387_15
  have hr := e_387_15
  linear_combination hr

theorem publicBatchWrapper86_f7399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 67) = a (.wire 30 39) * a (.virt 5890) := by
  have c24591 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24592 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24593 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_16
  simp only [← c24591, ← c24592, ← c24593] at e_387_16
  have hr := e_387_16
  linear_combination hr

theorem publicBatchWrapper86_f7400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 71) = a (.wire 30 39) * a (.virt 5891) := by
  have c24594 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24595 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24596 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_17
  simp only [← c24594, ← c24595, ← c24596] at e_387_17
  have hr := e_387_17
  linear_combination hr

theorem publicBatchWrapper86_f7401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 75) = a (.wire 30 39) * a (.virt 5892) := by
  have c24597 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24598 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24599 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_18
  simp only [← c24597, ← c24598, ← c24599] at e_387_18
  have hr := e_387_18
  linear_combination hr

theorem publicBatchWrapper86_f7402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 79) = a (.wire 30 39) * a (.virt 5893) := by
  have c24600 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24601 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24602 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_19
  simp only [← c24600, ← c24601, ← c24602] at e_387_19
  have hr := e_387_19
  linear_combination hr

theorem publicBatchWrapper86_f7403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 3) = a (.wire 30 39) * a (.virt 5894) := by
  have c24603 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24604 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24605 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_0
  simp only [← c24603, ← c24604, ← c24605] at e_388_0
  have hr := e_388_0
  linear_combination hr

theorem publicBatchWrapper86_f7404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 7) = a (.wire 30 39) * a (.virt 5895) := by
  have c24606 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24607 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24608 := (publicBatchWrapper86_copies769 a h).1
  have e_388_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_1
  simp only [← c24606, ← c24607, ← c24608] at e_388_1
  have hr := e_388_1
  linear_combination hr

theorem publicBatchWrapper86_f7405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 11) = a (.wire 30 39) * a (.virt 5896) := by
  have c24609 := (publicBatchWrapper86_copies769 a h).2.1
  have c24610 := (publicBatchWrapper86_copies769 a h).2.2.1
  have c24611 := (publicBatchWrapper86_copies769 a h).2.2.2.1
  have e_388_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_2
  simp only [← c24609, ← c24610, ← c24611] at e_388_2
  have hr := e_388_2
  linear_combination hr

theorem publicBatchWrapper86_f7406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 15) = a (.wire 30 39) * a (.virt 5897) := by
  have c24612 := (publicBatchWrapper86_copies769 a h).2.2.2.2.1
  have c24613 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.1
  have c24614 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.1
  have e_388_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_3
  simp only [← c24612, ← c24613, ← c24614] at e_388_3
  have hr := e_388_3
  linear_combination hr

theorem publicBatchWrapper86_f7407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 19) = a (.wire 30 39) * a (.virt 5898) := by
  have c24615 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.1
  have c24616 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.1
  have c24617 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.1
  have e_388_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_4
  simp only [← c24615, ← c24616, ← c24617] at e_388_4
  have hr := e_388_4
  linear_combination hr

theorem publicBatchWrapper86_f7408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 23) = a (.wire 30 39) * a (.virt 5899) := by
  have c24618 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24619 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24620 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_5
  simp only [← c24618, ← c24619, ← c24620] at e_388_5
  have hr := e_388_5
  linear_combination hr

theorem publicBatchWrapper86_f7409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 27) = a (.wire 30 39) * a (.virt 5900) := by
  have c24621 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24622 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24623 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_6
  simp only [← c24621, ← c24622, ← c24623] at e_388_6
  have hr := e_388_6
  linear_combination hr

theorem publicBatchWrapper86_f7410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 31) = a (.wire 30 39) * a (.virt 5901) := by
  have c24624 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24625 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24626 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_7
  simp only [← c24624, ← c24625, ← c24626] at e_388_7
  have hr := e_388_7
  linear_combination hr

theorem publicBatchWrapper86_f7411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 35) = a (.wire 30 39) * a (.virt 5902) := by
  have c24627 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24628 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24629 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_8
  simp only [← c24627, ← c24628, ← c24629] at e_388_8
  have hr := e_388_8
  linear_combination hr

theorem publicBatchWrapper86_f7412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 39) = a (.wire 30 39) * a (.virt 5903) := by
  have c24630 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24631 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24632 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_9
  simp only [← c24630, ← c24631, ← c24632] at e_388_9
  have hr := e_388_9
  linear_combination hr

theorem publicBatchWrapper86_f7413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 43) = a (.wire 30 39) * a (.virt 5904) := by
  have c24633 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24634 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24635 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_10
  simp only [← c24633, ← c24634, ← c24635] at e_388_10
  have hr := e_388_10
  linear_combination hr

theorem publicBatchWrapper86_f7414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 47) = a (.wire 30 39) * a (.virt 5905) := by
  have c24636 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24637 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24638 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_11
  simp only [← c24636, ← c24637, ← c24638] at e_388_11
  have hr := e_388_11
  linear_combination hr

theorem publicBatchWrapper86_f7415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 51) = a (.wire 30 39) * a (.virt 5906) := by
  have c24639 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24640 := (publicBatchWrapper86_copies770 a h).1
  have c24641 := (publicBatchWrapper86_copies770 a h).2.1
  have e_388_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_12
  simp only [← c24639, ← c24640, ← c24641] at e_388_12
  have hr := e_388_12
  linear_combination hr

theorem publicBatchWrapper86_f7416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 55) = a (.wire 30 39) * a (.virt 5907) := by
  have c24642 := (publicBatchWrapper86_copies770 a h).2.2.1
  have c24643 := (publicBatchWrapper86_copies770 a h).2.2.2.1
  have c24644 := (publicBatchWrapper86_copies770 a h).2.2.2.2.1
  have e_388_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_13
  simp only [← c24642, ← c24643, ← c24644] at e_388_13
  have hr := e_388_13
  linear_combination hr

theorem publicBatchWrapper86_f7417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 59) = a (.wire 30 39) * a (.virt 5908) := by
  have c24645 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.1
  have c24646 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.1
  have c24647 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.1
  have e_388_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_14
  simp only [← c24645, ← c24646, ← c24647] at e_388_14
  have hr := e_388_14
  linear_combination hr

theorem publicBatchWrapper86_f7418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 63) = a (.wire 30 39) * a (.virt 5909) := by
  have c24648 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.1
  have c24649 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.1
  have c24650 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_388_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_15
  simp only [← c24648, ← c24649, ← c24650] at e_388_15
  have hr := e_388_15
  linear_combination hr

theorem publicBatchWrapper86_f7419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 67) = a (.wire 30 39) * a (.virt 5910) := by
  have c24651 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24652 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24653 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_16
  simp only [← c24651, ← c24652, ← c24653] at e_388_16
  have hr := e_388_16
  linear_combination hr

theorem publicBatchWrapper86_f7420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 71) = a (.wire 30 39) * a (.virt 5911) := by
  have c24654 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24655 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24656 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_17
  simp only [← c24654, ← c24655, ← c24656] at e_388_17
  have hr := e_388_17
  linear_combination hr

theorem publicBatchWrapper86_f7421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 75) = a (.wire 30 39) * a (.virt 5912) := by
  have c24657 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24658 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24659 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_18
  simp only [← c24657, ← c24658, ← c24659] at e_388_18
  have hr := e_388_18
  linear_combination hr

theorem publicBatchWrapper86_f7422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 79) = a (.wire 30 39) * a (.virt 5913) := by
  have c24660 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24661 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24662 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_19
  simp only [← c24660, ← c24661, ← c24662] at e_388_19
  have hr := e_388_19
  linear_combination hr

theorem publicBatchWrapper86_f7423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 3) = a (.wire 30 39) * a (.virt 5914) := by
  have c24663 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24664 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24665 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_0
  simp only [← c24663, ← c24664, ← c24665] at e_389_0
  have hr := e_389_0
  linear_combination hr

theorem publicBatchWrapper86_f7424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 7) = a (.wire 30 39) * a (.virt 5915) := by
  have c24666 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24667 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24668 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_1
  simp only [← c24666, ← c24667, ← c24668] at e_389_1
  have hr := e_389_1
  linear_combination hr

theorem publicBatchWrapper86_f7425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 11) = a (.wire 30 39) * a (.virt 5916) := by
  have c24669 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24670 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24671 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_389_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_2
  simp only [← c24669, ← c24670, ← c24671] at e_389_2
  have hr := e_389_2
  linear_combination hr

theorem publicBatchWrapper86_f7426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 15) = a (.wire 30 39) * a (.virt 5917) := by
  have c24672 := (publicBatchWrapper86_copies771 a h).1
  have c24673 := (publicBatchWrapper86_copies771 a h).2.1
  have c24674 := (publicBatchWrapper86_copies771 a h).2.2.1
  have e_389_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_3
  simp only [← c24672, ← c24673, ← c24674] at e_389_3
  have hr := e_389_3
  linear_combination hr

theorem publicBatchWrapper86_f7427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 19) = a (.wire 30 39) * a (.virt 5918) := by
  have c24675 := (publicBatchWrapper86_copies771 a h).2.2.2.1
  have c24676 := (publicBatchWrapper86_copies771 a h).2.2.2.2.1
  have c24677 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.1
  have e_389_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_4
  simp only [← c24675, ← c24676, ← c24677] at e_389_4
  have hr := e_389_4
  linear_combination hr

theorem publicBatchWrapper86_f7428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 23) = a (.wire 30 39) * a (.virt 5919) := by
  have c24678 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.1
  have c24679 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.1
  have c24680 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.1
  have e_389_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_5
  simp only [← c24678, ← c24679, ← c24680] at e_389_5
  have hr := e_389_5
  linear_combination hr

theorem publicBatchWrapper86_f7429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 27) = a (.wire 30 39) * a (.virt 5920) := by
  have c24681 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.1
  have c24682 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24683 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_6
  simp only [← c24681, ← c24682, ← c24683] at e_389_6
  have hr := e_389_6
  linear_combination hr

theorem publicBatchWrapper86_f7430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 31) = a (.wire 30 39) * a (.virt 5921) := by
  have c24684 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24685 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24686 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_7
  simp only [← c24684, ← c24685, ← c24686] at e_389_7
  have hr := e_389_7
  linear_combination hr

theorem publicBatchWrapper86_f7431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 35) = a (.wire 30 39) * a (.virt 5922) := by
  have c24687 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24688 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24689 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_8
  simp only [← c24687, ← c24688, ← c24689] at e_389_8
  have hr := e_389_8
  linear_combination hr

theorem publicBatchWrapper86_f7432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 39) = a (.wire 30 39) * a (.virt 5923) := by
  have c24690 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24691 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24692 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_9
  simp only [← c24690, ← c24691, ← c24692] at e_389_9
  have hr := e_389_9
  linear_combination hr

theorem publicBatchWrapper86_f7433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 43) = a (.wire 30 39) * a (.virt 5924) := by
  have c24693 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24694 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24695 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_10
  simp only [← c24693, ← c24694, ← c24695] at e_389_10
  have hr := e_389_10
  linear_combination hr

theorem publicBatchWrapper86_f7434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 47) = a (.wire 30 39) * a (.virt 5925) := by
  have c24696 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24697 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24698 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_11
  simp only [← c24696, ← c24697, ← c24698] at e_389_11
  have hr := e_389_11
  linear_combination hr

theorem publicBatchWrapper86_f7435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 51) = a (.wire 30 39) * a (.virt 5926) := by
  have c24699 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24700 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24701 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_12
  simp only [← c24699, ← c24700, ← c24701] at e_389_12
  have hr := e_389_12
  linear_combination hr

theorem publicBatchWrapper86_f7436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 55) = a (.wire 30 39) * a (.virt 5927) := by
  have c24702 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24703 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24704 := (publicBatchWrapper86_copies772 a h).1
  have e_389_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_13
  simp only [← c24702, ← c24703, ← c24704] at e_389_13
  have hr := e_389_13
  linear_combination hr

theorem publicBatchWrapper86_f7437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 59) = a (.wire 30 39) * a (.virt 5928) := by
  have c24705 := (publicBatchWrapper86_copies772 a h).2.1
  have c24706 := (publicBatchWrapper86_copies772 a h).2.2.1
  have c24707 := (publicBatchWrapper86_copies772 a h).2.2.2.1
  have e_389_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_14
  simp only [← c24705, ← c24706, ← c24707] at e_389_14
  have hr := e_389_14
  linear_combination hr

theorem publicBatchWrapper86_f7438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 63) = a (.wire 30 39) * a (.virt 5929) := by
  have c24708 := (publicBatchWrapper86_copies772 a h).2.2.2.2.1
  have c24709 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.1
  have c24710 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.1
  have e_389_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_15
  simp only [← c24708, ← c24709, ← c24710] at e_389_15
  have hr := e_389_15
  linear_combination hr

theorem publicBatchWrapper86_f7439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 67) = a (.wire 30 39) * a (.virt 5930) := by
  have c24711 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.1
  have c24712 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.1
  have c24713 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.1
  have e_389_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_16
  simp only [← c24711, ← c24712, ← c24713] at e_389_16
  have hr := e_389_16
  linear_combination hr

theorem publicBatchWrapper86_f7440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 71) = a (.wire 30 39) * a (.virt 5931) := by
  have c24714 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24715 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24716 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_17
  simp only [← c24714, ← c24715, ← c24716] at e_389_17
  have hr := e_389_17
  linear_combination hr

theorem publicBatchWrapper86_f7441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 75) = a (.wire 30 39) * a (.virt 5932) := by
  have c24717 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24718 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24719 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_18
  simp only [← c24717, ← c24718, ← c24719] at e_389_18
  have hr := e_389_18
  linear_combination hr

theorem publicBatchWrapper86_f7442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 79) = a (.wire 30 39) * a (.virt 5933) := by
  have c24720 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24721 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24722 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_19
  simp only [← c24720, ← c24721, ← c24722] at e_389_19
  have hr := e_389_19
  linear_combination hr

theorem publicBatchWrapper86_f7443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 3) = a (.wire 30 39) * a (.virt 5934) := by
  have c24723 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24724 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24725 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_0
  simp only [← c24723, ← c24724, ← c24725] at e_390_0
  have hr := e_390_0
  linear_combination hr

theorem publicBatchWrapper86_f7444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 7) = a (.wire 30 39) * a (.virt 5935) := by
  have c24726 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24727 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24728 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_1
  simp only [← c24726, ← c24727, ← c24728] at e_390_1
  have hr := e_390_1
  linear_combination hr

theorem publicBatchWrapper86_f7445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 11) = a (.wire 30 39) * a (.virt 5936) := by
  have c24729 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24730 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24731 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_2
  simp only [← c24729, ← c24730, ← c24731] at e_390_2
  have hr := e_390_2
  linear_combination hr

theorem publicBatchWrapper86_f7446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 15) = a (.wire 30 39) * a (.virt 5937) := by
  have c24732 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24733 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24734 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_3
  simp only [← c24732, ← c24733, ← c24734] at e_390_3
  have hr := e_390_3
  linear_combination hr

theorem publicBatchWrapper86_f7447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 19) = a (.wire 30 39) * a (.virt 5938) := by
  have c24735 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24736 := (publicBatchWrapper86_copies773 a h).1
  have c24737 := (publicBatchWrapper86_copies773 a h).2.1
  have e_390_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_4
  simp only [← c24735, ← c24736, ← c24737] at e_390_4
  have hr := e_390_4
  linear_combination hr

theorem publicBatchWrapper86_f7448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 23) = a (.wire 30 39) * a (.virt 5939) := by
  have c24738 := (publicBatchWrapper86_copies773 a h).2.2.1
  have c24739 := (publicBatchWrapper86_copies773 a h).2.2.2.1
  have c24740 := (publicBatchWrapper86_copies773 a h).2.2.2.2.1
  have e_390_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_5
  simp only [← c24738, ← c24739, ← c24740] at e_390_5
  have hr := e_390_5
  linear_combination hr

theorem publicBatchWrapper86_f7449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 27) = a (.wire 30 39) * a (.virt 5940) := by
  have c24741 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.1
  have c24742 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.1
  have c24743 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.1
  have e_390_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_6
  simp only [← c24741, ← c24742, ← c24743] at e_390_6
  have hr := e_390_6
  linear_combination hr

theorem publicBatchWrapper86_f7450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 31) = a (.wire 30 39) * a (.virt 5941) := by
  have c24744 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.1
  have c24745 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.1
  have c24746 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_390_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_7
  simp only [← c24744, ← c24745, ← c24746] at e_390_7
  have hr := e_390_7
  linear_combination hr

theorem publicBatchWrapper86_f7451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 35) = a (.wire 30 39) * a (.virt 5942) := by
  have c24747 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24748 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24749 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_8
  simp only [← c24747, ← c24748, ← c24749] at e_390_8
  have hr := e_390_8
  linear_combination hr

theorem publicBatchWrapper86_f7452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 39) = a (.wire 30 39) * a (.virt 5943) := by
  have c24750 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24751 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24752 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_9
  simp only [← c24750, ← c24751, ← c24752] at e_390_9
  have hr := e_390_9
  linear_combination hr

theorem publicBatchWrapper86_f7453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 43) = a (.wire 30 39) * a (.virt 5944) := by
  have c24753 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24754 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24755 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_10
  simp only [← c24753, ← c24754, ← c24755] at e_390_10
  have hr := e_390_10
  linear_combination hr

theorem publicBatchWrapper86_f7454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 47) = a (.wire 30 39) * a (.virt 5945) := by
  have c24756 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24757 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24758 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_11
  simp only [← c24756, ← c24757, ← c24758] at e_390_11
  have hr := e_390_11
  linear_combination hr

theorem publicBatchWrapper86_f7455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 51) = a (.wire 30 39) * a (.virt 5946) := by
  have c24759 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24760 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24761 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_12
  simp only [← c24759, ← c24760, ← c24761] at e_390_12
  have hr := e_390_12
  linear_combination hr

theorem publicBatchWrapper86_f7456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 55) = a (.wire 30 39) * a (.virt 5947) := by
  have c24762 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24763 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24764 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_13
  simp only [← c24762, ← c24763, ← c24764] at e_390_13
  have hr := e_390_13
  linear_combination hr

theorem publicBatchWrapper86_f7457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 59) = a (.wire 30 39) * a (.virt 5948) := by
  have c24765 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24766 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24767 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_390_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_14
  simp only [← c24765, ← c24766, ← c24767] at e_390_14
  have hr := e_390_14
  linear_combination hr

theorem publicBatchWrapper86_f7458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 63) = a (.wire 30 39) * a (.virt 5949) := by
  have c24768 := (publicBatchWrapper86_copies774 a h).1
  have c24769 := (publicBatchWrapper86_copies774 a h).2.1
  have c24770 := (publicBatchWrapper86_copies774 a h).2.2.1
  have e_390_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_15
  simp only [← c24768, ← c24769, ← c24770] at e_390_15
  have hr := e_390_15
  linear_combination hr

theorem publicBatchWrapper86_f7459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 67) = a (.wire 30 39) * a (.virt 5950) := by
  have c24771 := (publicBatchWrapper86_copies774 a h).2.2.2.1
  have c24772 := (publicBatchWrapper86_copies774 a h).2.2.2.2.1
  have c24773 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.1
  have e_390_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_16
  simp only [← c24771, ← c24772, ← c24773] at e_390_16
  have hr := e_390_16
  linear_combination hr

theorem publicBatchWrapper86_f7460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 71) = a (.wire 30 39) * a (.virt 5951) := by
  have c24774 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.1
  have c24775 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.1
  have c24776 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.1
  have e_390_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_17
  simp only [← c24774, ← c24775, ← c24776] at e_390_17
  have hr := e_390_17
  linear_combination hr

theorem publicBatchWrapper86_f7461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 75) = a (.wire 30 39) * a (.virt 5952) := by
  have c24777 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.1
  have c24778 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24779 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_18
  simp only [← c24777, ← c24778, ← c24779] at e_390_18
  have hr := e_390_18
  linear_combination hr

theorem publicBatchWrapper86_f7462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 79) = a (.wire 30 39) * a (.virt 5953) := by
  have c24780 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24781 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24782 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_19
  simp only [← c24780, ← c24781, ← c24782] at e_390_19
  have hr := e_390_19
  linear_combination hr

theorem publicBatchWrapper86_f7463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 3) = a (.wire 30 39) * a (.virt 5954) := by
  have c24783 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24784 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24785 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_0
  simp only [← c24783, ← c24784, ← c24785] at e_391_0
  have hr := e_391_0
  linear_combination hr

theorem publicBatchWrapper86_f7464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 7) = a (.wire 30 39) * a (.virt 5955) := by
  have c24786 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24787 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24788 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_1
  simp only [← c24786, ← c24787, ← c24788] at e_391_1
  have hr := e_391_1
  linear_combination hr

theorem publicBatchWrapper86_f7465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 11) = a (.wire 30 39) * a (.virt 5956) := by
  have c24789 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24790 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24791 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_2
  simp only [← c24789, ← c24790, ← c24791] at e_391_2
  have hr := e_391_2
  linear_combination hr

theorem publicBatchWrapper86_f7466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 15) = a (.wire 30 39) * a (.virt 5957) := by
  have c24792 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24793 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24794 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_3
  simp only [← c24792, ← c24793, ← c24794] at e_391_3
  have hr := e_391_3
  linear_combination hr

theorem publicBatchWrapper86_f7467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 19) = a (.wire 30 39) * a (.virt 5958) := by
  have c24795 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24796 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24797 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_4
  simp only [← c24795, ← c24796, ← c24797] at e_391_4
  have hr := e_391_4
  linear_combination hr

theorem publicBatchWrapper86_f7468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 23) = a (.wire 30 39) * a (.virt 5959) := by
  have c24798 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24799 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24800 := (publicBatchWrapper86_copies775 a h).1
  have e_391_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_5
  simp only [← c24798, ← c24799, ← c24800] at e_391_5
  have hr := e_391_5
  linear_combination hr

theorem publicBatchWrapper86_f7469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 27) = a (.wire 30 39) * a (.virt 5960) := by
  have c24801 := (publicBatchWrapper86_copies775 a h).2.1
  have c24802 := (publicBatchWrapper86_copies775 a h).2.2.1
  have c24803 := (publicBatchWrapper86_copies775 a h).2.2.2.1
  have e_391_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_6
  simp only [← c24801, ← c24802, ← c24803] at e_391_6
  have hr := e_391_6
  linear_combination hr

theorem publicBatchWrapper86_f7470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 31) = a (.wire 30 39) * a (.virt 5961) := by
  have c24804 := (publicBatchWrapper86_copies775 a h).2.2.2.2.1
  have c24805 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.1
  have c24806 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.1
  have e_391_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_7
  simp only [← c24804, ← c24805, ← c24806] at e_391_7
  have hr := e_391_7
  linear_combination hr

theorem publicBatchWrapper86_f7471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 35) = a (.wire 30 39) * a (.virt 5962) := by
  have c24807 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.1
  have c24808 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.1
  have c24809 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.1
  have e_391_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_8
  simp only [← c24807, ← c24808, ← c24809] at e_391_8
  have hr := e_391_8
  linear_combination hr

theorem publicBatchWrapper86_f7472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 39) = a (.wire 30 39) * a (.virt 5963) := by
  have c24810 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24811 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24812 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_9
  simp only [← c24810, ← c24811, ← c24812] at e_391_9
  have hr := e_391_9
  linear_combination hr

theorem publicBatchWrapper86_f7473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 43) = a (.wire 30 39) * a (.virt 5964) := by
  have c24813 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24814 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24815 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_10
  simp only [← c24813, ← c24814, ← c24815] at e_391_10
  have hr := e_391_10
  linear_combination hr

theorem publicBatchWrapper86_f7474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 47) = a (.wire 30 39) * a (.virt 5965) := by
  have c24816 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24817 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24818 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_11
  simp only [← c24816, ← c24817, ← c24818] at e_391_11
  have hr := e_391_11
  linear_combination hr

theorem publicBatchWrapper86_f7475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 51) = a (.wire 30 39) * a (.virt 5966) := by
  have c24819 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24820 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24821 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_12
  simp only [← c24819, ← c24820, ← c24821] at e_391_12
  have hr := e_391_12
  linear_combination hr

theorem publicBatchWrapper86_f7476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 55) = a (.wire 30 39) * a (.virt 5967) := by
  have c24822 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24823 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24824 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_13
  simp only [← c24822, ← c24823, ← c24824] at e_391_13
  have hr := e_391_13
  linear_combination hr

theorem publicBatchWrapper86_f7477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 59) = a (.wire 30 39) * a (.virt 5968) := by
  have c24825 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24826 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24827 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_14
  simp only [← c24825, ← c24826, ← c24827] at e_391_14
  have hr := e_391_14
  linear_combination hr

theorem publicBatchWrapper86_f7478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 63) = a (.wire 30 39) * a (.virt 5969) := by
  have c24828 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24829 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24830 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_15
  simp only [← c24828, ← c24829, ← c24830] at e_391_15
  have hr := e_391_15
  linear_combination hr

theorem publicBatchWrapper86_f7479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 67) = a (.wire 30 75) * a (.virt 6010) := by
  have c24831 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24832 := (publicBatchWrapper86_copies776 a h).1
  have c24833 := (publicBatchWrapper86_copies776 a h).2.1
  have e_391_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_16
  simp only [← c24831, ← c24832, ← c24833] at e_391_16
  have hr := e_391_16
  linear_combination hr

theorem publicBatchWrapper86_f7480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 71) = a (.wire 30 75) * a (.virt 6011) := by
  have c24834 := (publicBatchWrapper86_copies776 a h).2.2.1
  have c24835 := (publicBatchWrapper86_copies776 a h).2.2.2.1
  have c24836 := (publicBatchWrapper86_copies776 a h).2.2.2.2.1
  have e_391_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_17
  simp only [← c24834, ← c24835, ← c24836] at e_391_17
  have hr := e_391_17
  linear_combination hr

theorem publicBatchWrapper86_f7481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 75) = a (.wire 30 75) * a (.virt 6012) := by
  have c24837 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.1
  have c24838 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.1
  have c24839 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.1
  have e_391_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_18
  simp only [← c24837, ← c24838, ← c24839] at e_391_18
  have hr := e_391_18
  linear_combination hr

theorem publicBatchWrapper86_f7482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 79) = a (.wire 30 75) * a (.virt 6013) := by
  have c24840 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.1
  have c24841 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.1
  have c24842 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_391_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_19
  simp only [← c24840, ← c24841, ← c24842] at e_391_19
  have hr := e_391_19
  linear_combination hr

theorem publicBatchWrapper86_f7483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 3) = a (.wire 30 75) * a (.virt 6014) := by
  have c24843 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24844 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24845 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_0
  simp only [← c24843, ← c24844, ← c24845] at e_392_0
  have hr := e_392_0
  linear_combination hr

theorem publicBatchWrapper86_f7484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 7) = a (.wire 30 75) * a (.virt 6015) := by
  have c24846 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24847 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24848 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_1
  simp only [← c24846, ← c24847, ← c24848] at e_392_1
  have hr := e_392_1
  linear_combination hr

theorem publicBatchWrapper86_f7485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 11) = a (.wire 30 75) * a (.virt 6016) := by
  have c24849 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24850 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24851 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_2
  simp only [← c24849, ← c24850, ← c24851] at e_392_2
  have hr := e_392_2
  linear_combination hr

theorem publicBatchWrapper86_f7486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 15) = a (.wire 30 75) * a (.virt 6017) := by
  have c24852 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24853 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24854 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_3
  simp only [← c24852, ← c24853, ← c24854] at e_392_3
  have hr := e_392_3
  linear_combination hr

theorem publicBatchWrapper86_f7487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 19) = a (.wire 30 75) * a (.virt 6018) := by
  have c24855 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24856 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24857 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_4
  simp only [← c24855, ← c24856, ← c24857] at e_392_4
  have hr := e_392_4
  linear_combination hr

theorem publicBatchWrapper86_f7488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 23) = a (.wire 30 75) * a (.virt 6019) := by
  have c24858 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24859 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24860 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_5
  simp only [← c24858, ← c24859, ← c24860] at e_392_5
  have hr := e_392_5
  linear_combination hr

theorem publicBatchWrapper86_f7489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 27) = a (.wire 30 75) * a (.virt 6020) := by
  have c24861 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24862 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24863 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_392_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_6
  simp only [← c24861, ← c24862, ← c24863] at e_392_6
  have hr := e_392_6
  linear_combination hr

theorem publicBatchWrapper86_f7490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 31) = a (.wire 30 75) * a (.virt 6021) := by
  have c24864 := (publicBatchWrapper86_copies777 a h).1
  have c24865 := (publicBatchWrapper86_copies777 a h).2.1
  have c24866 := (publicBatchWrapper86_copies777 a h).2.2.1
  have e_392_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_7
  simp only [← c24864, ← c24865, ← c24866] at e_392_7
  have hr := e_392_7
  linear_combination hr

theorem publicBatchWrapper86_f7491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 35) = a (.wire 30 75) * a (.virt 6022) := by
  have c24867 := (publicBatchWrapper86_copies777 a h).2.2.2.1
  have c24868 := (publicBatchWrapper86_copies777 a h).2.2.2.2.1
  have c24869 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.1
  have e_392_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_8
  simp only [← c24867, ← c24868, ← c24869] at e_392_8
  have hr := e_392_8
  linear_combination hr

theorem publicBatchWrapper86_f7492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 39) = a (.wire 30 75) * a (.virt 6023) := by
  have c24870 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.1
  have c24871 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.1
  have c24872 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.1
  have e_392_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_9
  simp only [← c24870, ← c24871, ← c24872] at e_392_9
  have hr := e_392_9
  linear_combination hr

theorem publicBatchWrapper86_f7493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 43) = a (.wire 30 75) * a (.virt 6024) := by
  have c24873 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.1
  have c24874 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24875 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_10
  simp only [← c24873, ← c24874, ← c24875] at e_392_10
  have hr := e_392_10
  linear_combination hr

theorem publicBatchWrapper86_f7494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 47) = a (.wire 30 75) * a (.virt 6025) := by
  have c24876 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24877 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24878 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_11
  simp only [← c24876, ← c24877, ← c24878] at e_392_11
  have hr := e_392_11
  linear_combination hr

theorem publicBatchWrapper86_f7495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 51) = a (.wire 30 75) * a (.virt 6026) := by
  have c24879 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24880 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24881 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_12
  simp only [← c24879, ← c24880, ← c24881] at e_392_12
  have hr := e_392_12
  linear_combination hr

theorem publicBatchWrapper86_f7496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 55) = a (.wire 30 75) * a (.virt 6027) := by
  have c24882 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24883 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24884 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_13
  simp only [← c24882, ← c24883, ← c24884] at e_392_13
  have hr := e_392_13
  linear_combination hr

theorem publicBatchWrapper86_f7497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 59) = a (.wire 30 75) * a (.virt 6028) := by
  have c24885 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24886 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24887 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_14
  simp only [← c24885, ← c24886, ← c24887] at e_392_14
  have hr := e_392_14
  linear_combination hr

theorem publicBatchWrapper86_f7498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 63) = a (.wire 30 75) * a (.virt 6029) := by
  have c24888 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24889 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24890 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_15
  simp only [← c24888, ← c24889, ← c24890] at e_392_15
  have hr := e_392_15
  linear_combination hr

theorem publicBatchWrapper86_f7499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 67) = a (.wire 30 75) * a (.virt 6030) := by
  have c24891 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24892 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24893 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_16
  simp only [← c24891, ← c24892, ← c24893] at e_392_16
  have hr := e_392_16
  linear_combination hr

theorem publicBatchWrapper86_f7500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 71) = a (.wire 30 75) * a (.virt 6031) := by
  have c24894 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24895 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24896 := (publicBatchWrapper86_copies778 a h).1
  have e_392_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_17
  simp only [← c24894, ← c24895, ← c24896] at e_392_17
  have hr := e_392_17
  linear_combination hr

theorem publicBatchWrapper86_f7501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 75) = a (.wire 30 75) * a (.virt 6032) := by
  have c24897 := (publicBatchWrapper86_copies778 a h).2.1
  have c24898 := (publicBatchWrapper86_copies778 a h).2.2.1
  have c24899 := (publicBatchWrapper86_copies778 a h).2.2.2.1
  have e_392_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_18
  simp only [← c24897, ← c24898, ← c24899] at e_392_18
  have hr := e_392_18
  linear_combination hr

theorem publicBatchWrapper86_f7502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 79) = a (.wire 30 75) * a (.virt 6033) := by
  have c24900 := (publicBatchWrapper86_copies778 a h).2.2.2.2.1
  have c24901 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.1
  have c24902 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.1
  have e_392_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_19
  simp only [← c24900, ← c24901, ← c24902] at e_392_19
  have hr := e_392_19
  linear_combination hr

theorem publicBatchWrapper86_f7503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 3) = a (.wire 30 75) * a (.virt 6034) := by
  have c24903 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.1
  have c24904 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.1
  have c24905 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.1
  have e_393_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_0
  simp only [← c24903, ← c24904, ← c24905] at e_393_0
  have hr := e_393_0
  linear_combination hr

theorem publicBatchWrapper86_f7504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 7) = a (.wire 30 75) * a (.virt 6035) := by
  have c24906 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24907 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24908 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_1
  simp only [← c24906, ← c24907, ← c24908] at e_393_1
  have hr := e_393_1
  linear_combination hr

theorem publicBatchWrapper86_f7505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 11) = a (.wire 30 75) * a (.virt 6036) := by
  have c24909 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24910 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24911 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_2
  simp only [← c24909, ← c24910, ← c24911] at e_393_2
  have hr := e_393_2
  linear_combination hr

theorem publicBatchWrapper86_f7506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 15) = a (.wire 30 75) * a (.virt 6037) := by
  have c24912 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24913 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24914 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_3
  simp only [← c24912, ← c24913, ← c24914] at e_393_3
  have hr := e_393_3
  linear_combination hr

theorem publicBatchWrapper86_f7507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 19) = a (.wire 30 75) * a (.virt 6038) := by
  have c24915 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24916 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24917 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_4
  simp only [← c24915, ← c24916, ← c24917] at e_393_4
  have hr := e_393_4
  linear_combination hr

theorem publicBatchWrapper86_f7508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 23) = a (.wire 30 75) * a (.virt 6039) := by
  have c24918 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24919 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24920 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_5
  simp only [← c24918, ← c24919, ← c24920] at e_393_5
  have hr := e_393_5
  linear_combination hr

theorem publicBatchWrapper86_f7509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 27) = a (.wire 30 75) * a (.virt 6040) := by
  have c24921 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24922 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24923 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_6
  simp only [← c24921, ← c24922, ← c24923] at e_393_6
  have hr := e_393_6
  linear_combination hr

theorem publicBatchWrapper86_f7510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 31) = a (.wire 30 75) * a (.virt 6041) := by
  have c24924 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24925 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24926 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_7
  simp only [← c24924, ← c24925, ← c24926] at e_393_7
  have hr := e_393_7
  linear_combination hr

theorem publicBatchWrapper86_f7511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 35) = a (.wire 30 75) * a (.virt 6042) := by
  have c24927 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24928 := (publicBatchWrapper86_copies779 a h).1
  have c24929 := (publicBatchWrapper86_copies779 a h).2.1
  have e_393_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_8
  simp only [← c24927, ← c24928, ← c24929] at e_393_8
  have hr := e_393_8
  linear_combination hr

theorem publicBatchWrapper86_f7512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 39) = a (.wire 30 75) * a (.virt 6043) := by
  have c24930 := (publicBatchWrapper86_copies779 a h).2.2.1
  have c24931 := (publicBatchWrapper86_copies779 a h).2.2.2.1
  have c24932 := (publicBatchWrapper86_copies779 a h).2.2.2.2.1
  have e_393_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_9
  simp only [← c24930, ← c24931, ← c24932] at e_393_9
  have hr := e_393_9
  linear_combination hr

theorem publicBatchWrapper86_f7513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 43) = a (.wire 30 75) * a (.virt 6044) := by
  have c24933 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.1
  have c24934 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.1
  have c24935 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.1
  have e_393_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_10
  simp only [← c24933, ← c24934, ← c24935] at e_393_10
  have hr := e_393_10
  linear_combination hr

theorem publicBatchWrapper86_f7514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 47) = a (.wire 30 75) * a (.virt 6045) := by
  have c24936 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.1
  have c24937 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.1
  have c24938 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_393_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_11
  simp only [← c24936, ← c24937, ← c24938] at e_393_11
  have hr := e_393_11
  linear_combination hr

theorem publicBatchWrapper86_f7515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 51) = a (.wire 30 75) * a (.virt 6046) := by
  have c24939 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24940 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24941 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_12
  simp only [← c24939, ← c24940, ← c24941] at e_393_12
  have hr := e_393_12
  linear_combination hr

theorem publicBatchWrapper86_f7516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 55) = a (.wire 30 75) * a (.virt 6047) := by
  have c24942 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24943 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24944 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_13
  simp only [← c24942, ← c24943, ← c24944] at e_393_13
  have hr := e_393_13
  linear_combination hr

theorem publicBatchWrapper86_f7517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 59) = a (.wire 30 75) * a (.virt 6048) := by
  have c24945 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24946 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24947 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_14
  simp only [← c24945, ← c24946, ← c24947] at e_393_14
  have hr := e_393_14
  linear_combination hr

theorem publicBatchWrapper86_f7518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 63) = a (.wire 30 75) * a (.virt 6049) := by
  have c24948 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24949 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24950 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_15
  simp only [← c24948, ← c24949, ← c24950] at e_393_15
  have hr := e_393_15
  linear_combination hr

theorem publicBatchWrapper86_f7519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 67) = a (.wire 30 75) * a (.virt 6050) := by
  have c24951 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24952 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24953 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_16
  simp only [← c24951, ← c24952, ← c24953] at e_393_16
  have hr := e_393_16
  linear_combination hr

theorem publicBatchWrapper86_f7520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 71) = a (.wire 30 75) * a (.virt 6051) := by
  have c24954 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24955 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24956 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_17
  simp only [← c24954, ← c24955, ← c24956] at e_393_17
  have hr := e_393_17
  linear_combination hr

theorem publicBatchWrapper86_f7521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 75) = a (.wire 30 75) * a (.virt 6052) := by
  have c24957 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24958 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24959 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_393_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_18
  simp only [← c24957, ← c24958, ← c24959] at e_393_18
  have hr := e_393_18
  linear_combination hr

theorem publicBatchWrapper86_f7522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 79) = a (.wire 30 75) * a (.virt 6053) := by
  have c24960 := (publicBatchWrapper86_copies780 a h).1
  have c24961 := (publicBatchWrapper86_copies780 a h).2.1
  have c24962 := (publicBatchWrapper86_copies780 a h).2.2.1
  have e_393_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_19
  simp only [← c24960, ← c24961, ← c24962] at e_393_19
  have hr := e_393_19
  linear_combination hr

theorem publicBatchWrapper86_f7523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 3) = a (.wire 30 75) * a (.virt 6054) := by
  have c24963 := (publicBatchWrapper86_copies780 a h).2.2.2.1
  have c24964 := (publicBatchWrapper86_copies780 a h).2.2.2.2.1
  have c24965 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.1
  have e_394_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_0
  simp only [← c24963, ← c24964, ← c24965] at e_394_0
  have hr := e_394_0
  linear_combination hr

theorem publicBatchWrapper86_f7524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 7) = a (.wire 30 75) * a (.virt 6055) := by
  have c24966 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.1
  have c24967 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.1
  have c24968 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.1
  have e_394_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_1
  simp only [← c24966, ← c24967, ← c24968] at e_394_1
  have hr := e_394_1
  linear_combination hr

theorem publicBatchWrapper86_f7525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 11) = a (.wire 30 75) * a (.virt 6056) := by
  have c24969 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.1
  have c24970 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24971 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_2
  simp only [← c24969, ← c24970, ← c24971] at e_394_2
  have hr := e_394_2
  linear_combination hr

theorem publicBatchWrapper86_f7526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 15) = a (.wire 30 75) * a (.virt 6057) := by
  have c24972 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24973 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24974 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_3
  simp only [← c24972, ← c24973, ← c24974] at e_394_3
  have hr := e_394_3
  linear_combination hr

theorem publicBatchWrapper86_f7527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 19) = a (.wire 30 75) * a (.virt 6058) := by
  have c24975 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24976 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24977 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_4
  simp only [← c24975, ← c24976, ← c24977] at e_394_4
  have hr := e_394_4
  linear_combination hr

theorem publicBatchWrapper86_f7528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 23) = a (.wire 30 75) * a (.virt 6059) := by
  have c24978 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24979 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24980 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_5
  simp only [← c24978, ← c24979, ← c24980] at e_394_5
  have hr := e_394_5
  linear_combination hr

theorem publicBatchWrapper86_f7529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 27) = a (.wire 30 75) * a (.virt 6060) := by
  have c24981 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24982 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24983 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_6
  simp only [← c24981, ← c24982, ← c24983] at e_394_6
  have hr := e_394_6
  linear_combination hr

theorem publicBatchWrapper86_f7530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 31) = a (.wire 30 75) * a (.virt 6061) := by
  have c24984 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24985 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24986 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_7
  simp only [← c24984, ← c24985, ← c24986] at e_394_7
  have hr := e_394_7
  linear_combination hr

theorem publicBatchWrapper86_f7531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 35) = a (.wire 30 75) * a (.virt 6062) := by
  have c24987 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24988 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24989 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_8
  simp only [← c24987, ← c24988, ← c24989] at e_394_8
  have hr := e_394_8
  linear_combination hr

theorem publicBatchWrapper86_f7532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 39) = a (.wire 30 75) * a (.virt 6063) := by
  have c24990 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24991 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24992 := (publicBatchWrapper86_copies781 a h).1
  have e_394_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_9
  simp only [← c24990, ← c24991, ← c24992] at e_394_9
  have hr := e_394_9
  linear_combination hr

theorem publicBatchWrapper86_f7533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 43) = a (.wire 30 75) * a (.virt 6064) := by
  have c24993 := (publicBatchWrapper86_copies781 a h).2.1
  have c24994 := (publicBatchWrapper86_copies781 a h).2.2.1
  have c24995 := (publicBatchWrapper86_copies781 a h).2.2.2.1
  have e_394_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_10
  simp only [← c24993, ← c24994, ← c24995] at e_394_10
  have hr := e_394_10
  linear_combination hr

theorem publicBatchWrapper86_f7534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 47) = a (.wire 30 75) * a (.virt 6065) := by
  have c24996 := (publicBatchWrapper86_copies781 a h).2.2.2.2.1
  have c24997 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.1
  have c24998 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.1
  have e_394_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_11
  simp only [← c24996, ← c24997, ← c24998] at e_394_11
  have hr := e_394_11
  linear_combination hr

theorem publicBatchWrapper86_f7535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 51) = a (.wire 30 75) * a (.virt 6066) := by
  have c24999 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.1
  have c25000 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.1
  have c25001 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.1
  have e_394_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_12
  simp only [← c24999, ← c25000, ← c25001] at e_394_12
  have hr := e_394_12
  linear_combination hr

theorem publicBatchWrapper86_f7536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 55) = a (.wire 30 75) * a (.virt 6067) := by
  have c25002 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25003 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25004 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_13
  simp only [← c25002, ← c25003, ← c25004] at e_394_13
  have hr := e_394_13
  linear_combination hr

theorem publicBatchWrapper86_f7537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 59) = a (.wire 30 75) * a (.virt 6068) := by
  have c25005 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25006 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25007 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_14
  simp only [← c25005, ← c25006, ← c25007] at e_394_14
  have hr := e_394_14
  linear_combination hr

theorem publicBatchWrapper86_f7538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 63) = a (.wire 30 75) * a (.virt 6069) := by
  have c25008 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25009 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25010 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_15
  simp only [← c25008, ← c25009, ← c25010] at e_394_15
  have hr := e_394_15
  linear_combination hr

theorem publicBatchWrapper86_f7539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 67) = a (.wire 30 75) * a (.virt 6070) := by
  have c25011 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25012 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25013 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_16
  simp only [← c25011, ← c25012, ← c25013] at e_394_16
  have hr := e_394_16
  linear_combination hr

theorem publicBatchWrapper86_f7540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 71) = a (.wire 30 75) * a (.virt 6071) := by
  have c25014 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25015 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25016 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_17
  simp only [← c25014, ← c25015, ← c25016] at e_394_17
  have hr := e_394_17
  linear_combination hr

theorem publicBatchWrapper86_f7541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 75) = a (.wire 30 75) * a (.virt 6072) := by
  have c25017 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25018 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25019 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_18
  simp only [← c25017, ← c25018, ← c25019] at e_394_18
  have hr := e_394_18
  linear_combination hr

theorem publicBatchWrapper86_f7542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 79) = a (.wire 30 75) * a (.virt 6073) := by
  have c25020 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25021 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25022 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_19
  simp only [← c25020, ← c25021, ← c25022] at e_394_19
  have hr := e_394_19
  linear_combination hr

theorem publicBatchWrapper86_f7543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 3) = a (.wire 30 75) * a (.virt 6074) := by
  have c25023 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25024 := (publicBatchWrapper86_copies782 a h).1
  have c25025 := (publicBatchWrapper86_copies782 a h).2.1
  have e_395_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_0
  simp only [← c25023, ← c25024, ← c25025] at e_395_0
  have hr := e_395_0
  linear_combination hr

theorem publicBatchWrapper86_f7544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 7) = a (.wire 30 75) * a (.virt 6075) := by
  have c25026 := (publicBatchWrapper86_copies782 a h).2.2.1
  have c25027 := (publicBatchWrapper86_copies782 a h).2.2.2.1
  have c25028 := (publicBatchWrapper86_copies782 a h).2.2.2.2.1
  have e_395_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_1
  simp only [← c25026, ← c25027, ← c25028] at e_395_1
  have hr := e_395_1
  linear_combination hr

theorem publicBatchWrapper86_f7545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 11) = a (.wire 30 75) * a (.virt 6076) := by
  have c25029 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.1
  have c25030 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.1
  have c25031 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.1
  have e_395_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_2
  simp only [← c25029, ← c25030, ← c25031] at e_395_2
  have hr := e_395_2
  linear_combination hr

theorem publicBatchWrapper86_f7546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 15) = a (.wire 30 75) * a (.virt 6077) := by
  have c25032 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.1
  have c25033 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.1
  have c25034 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_395_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_3
  simp only [← c25032, ← c25033, ← c25034] at e_395_3
  have hr := e_395_3
  linear_combination hr

theorem publicBatchWrapper86_f7547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 19) = a (.wire 30 75) * a (.virt 6078) := by
  have c25035 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25036 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25037 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_4
  simp only [← c25035, ← c25036, ← c25037] at e_395_4
  have hr := e_395_4
  linear_combination hr

theorem publicBatchWrapper86_f7548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 23) = a (.wire 30 75) * a (.virt 6079) := by
  have c25038 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25039 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25040 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_5
  simp only [← c25038, ← c25039, ← c25040] at e_395_5
  have hr := e_395_5
  linear_combination hr

theorem publicBatchWrapper86_f7549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 27) = a (.wire 30 75) * a (.virt 6080) := by
  have c25041 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25042 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25043 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_6
  simp only [← c25041, ← c25042, ← c25043] at e_395_6
  have hr := e_395_6
  linear_combination hr

theorem publicBatchWrapper86_f7550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 31) = a (.wire 30 75) * a (.virt 6081) := by
  have c25044 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25045 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25046 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_7
  simp only [← c25044, ← c25045, ← c25046] at e_395_7
  have hr := e_395_7
  linear_combination hr

theorem publicBatchWrapper86_f7551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 35) = a (.wire 30 75) * a (.virt 6082) := by
  have c25047 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25048 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25049 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_8
  simp only [← c25047, ← c25048, ← c25049] at e_395_8
  have hr := e_395_8
  linear_combination hr

theorem publicBatchWrapper86_f7552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 39) = a (.wire 30 75) * a (.virt 6083) := by
  have c25050 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25051 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25052 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_9
  simp only [← c25050, ← c25051, ← c25052] at e_395_9
  have hr := e_395_9
  linear_combination hr

theorem publicBatchWrapper86_f7553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 43) = a (.wire 30 75) * a (.virt 6084) := by
  have c25053 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25054 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25055 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_395_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_10
  simp only [← c25053, ← c25054, ← c25055] at e_395_10
  have hr := e_395_10
  linear_combination hr

theorem publicBatchWrapper86_f7554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 47) = a (.wire 30 75) * a (.virt 6085) := by
  have c25056 := (publicBatchWrapper86_copies783 a h).1
  have c25057 := (publicBatchWrapper86_copies783 a h).2.1
  have c25058 := (publicBatchWrapper86_copies783 a h).2.2.1
  have e_395_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_11
  simp only [← c25056, ← c25057, ← c25058] at e_395_11
  have hr := e_395_11
  linear_combination hr

theorem publicBatchWrapper86_f7555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 51) = a (.wire 30 75) * a (.virt 6086) := by
  have c25059 := (publicBatchWrapper86_copies783 a h).2.2.2.1
  have c25060 := (publicBatchWrapper86_copies783 a h).2.2.2.2.1
  have c25061 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.1
  have e_395_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_12
  simp only [← c25059, ← c25060, ← c25061] at e_395_12
  have hr := e_395_12
  linear_combination hr

theorem publicBatchWrapper86_f7556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 55) = a (.wire 30 75) * a (.virt 6087) := by
  have c25062 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.1
  have c25063 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.1
  have c25064 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.1
  have e_395_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_13
  simp only [← c25062, ← c25063, ← c25064] at e_395_13
  have hr := e_395_13
  linear_combination hr

theorem publicBatchWrapper86_f7557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 59) = a (.wire 30 75) * a (.virt 6088) := by
  have c25065 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.1
  have c25066 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25067 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_14
  simp only [← c25065, ← c25066, ← c25067] at e_395_14
  have hr := e_395_14
  linear_combination hr

theorem publicBatchWrapper86_f7558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 63) = a (.wire 30 75) * a (.virt 6089) := by
  have c25068 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25069 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25070 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_15
  simp only [← c25068, ← c25069, ← c25070] at e_395_15
  have hr := e_395_15
  linear_combination hr

theorem publicBatchWrapper86_f7559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 67) = a (.wire 30 75) * a (.virt 6090) := by
  have c25071 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25072 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25073 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_16
  simp only [← c25071, ← c25072, ← c25073] at e_395_16
  have hr := e_395_16
  linear_combination hr

theorem publicBatchWrapper86_f7560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 71) = a (.wire 30 75) * a (.virt 6091) := by
  have c25074 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25075 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25076 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_17
  simp only [← c25074, ← c25075, ← c25076] at e_395_17
  have hr := e_395_17
  linear_combination hr

theorem publicBatchWrapper86_f7561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 75) = a (.wire 30 75) * a (.virt 6092) := by
  have c25077 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25078 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25079 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_18
  simp only [← c25077, ← c25078, ← c25079] at e_395_18
  have hr := e_395_18
  linear_combination hr

theorem publicBatchWrapper86_f7562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 79) = a (.wire 30 75) * a (.virt 6093) := by
  have c25080 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25081 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25082 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_19
  simp only [← c25080, ← c25081, ← c25082] at e_395_19
  have hr := e_395_19
  linear_combination hr

theorem publicBatchWrapper86_f7563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 3) = a (.wire 30 75) * a (.virt 6094) := by
  have c25083 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25084 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25085 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_0
  simp only [← c25083, ← c25084, ← c25085] at e_396_0
  have hr := e_396_0
  linear_combination hr

theorem publicBatchWrapper86_f7564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 7) = a (.wire 30 75) * a (.virt 6095) := by
  have c25086 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25087 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25088 := (publicBatchWrapper86_copies784 a h).1
  have e_396_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_1
  simp only [← c25086, ← c25087, ← c25088] at e_396_1
  have hr := e_396_1
  linear_combination hr

theorem publicBatchWrapper86_f7565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 11) = a (.wire 30 75) * a (.virt 6096) := by
  have c25089 := (publicBatchWrapper86_copies784 a h).2.1
  have c25090 := (publicBatchWrapper86_copies784 a h).2.2.1
  have c25091 := (publicBatchWrapper86_copies784 a h).2.2.2.1
  have e_396_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_2
  simp only [← c25089, ← c25090, ← c25091] at e_396_2
  have hr := e_396_2
  linear_combination hr

theorem publicBatchWrapper86_f7566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 15) = a (.wire 30 75) * a (.virt 6097) := by
  have c25092 := (publicBatchWrapper86_copies784 a h).2.2.2.2.1
  have c25093 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.1
  have c25094 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.1
  have e_396_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_3
  simp only [← c25092, ← c25093, ← c25094] at e_396_3
  have hr := e_396_3
  linear_combination hr

theorem publicBatchWrapper86_f7567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 19) = a (.wire 30 75) * a (.virt 6098) := by
  have c25095 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.1
  have c25096 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.1
  have c25097 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.1
  have e_396_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_4
  simp only [← c25095, ← c25096, ← c25097] at e_396_4
  have hr := e_396_4
  linear_combination hr

theorem publicBatchWrapper86_f7568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 23) = a (.wire 30 75) * a (.virt 6099) := by
  have c25098 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25099 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25100 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_5
  simp only [← c25098, ← c25099, ← c25100] at e_396_5
  have hr := e_396_5
  linear_combination hr

theorem publicBatchWrapper86_f7569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 27) = a (.wire 30 75) * a (.virt 6100) := by
  have c25101 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25102 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25103 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_6
  simp only [← c25101, ← c25102, ← c25103] at e_396_6
  have hr := e_396_6
  linear_combination hr

theorem publicBatchWrapper86_f7570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 31) = a (.wire 30 75) * a (.virt 6101) := by
  have c25104 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25105 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25106 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_7
  simp only [← c25104, ← c25105, ← c25106] at e_396_7
  have hr := e_396_7
  linear_combination hr

theorem publicBatchWrapper86_f7571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 35) = a (.wire 30 75) * a (.virt 6102) := by
  have c25107 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25108 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25109 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_8
  simp only [← c25107, ← c25108, ← c25109] at e_396_8
  have hr := e_396_8
  linear_combination hr

theorem publicBatchWrapper86_f7572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 39) = a (.wire 30 75) * a (.virt 6103) := by
  have c25110 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25111 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25112 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_9
  simp only [← c25110, ← c25111, ← c25112] at e_396_9
  have hr := e_396_9
  linear_combination hr

theorem publicBatchWrapper86_f7573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 43) = a (.wire 30 75) * a (.virt 6104) := by
  have c25113 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25114 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25115 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_10
  simp only [← c25113, ← c25114, ← c25115] at e_396_10
  have hr := e_396_10
  linear_combination hr

theorem publicBatchWrapper86_f7574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 47) = a (.wire 30 75) * a (.virt 6105) := by
  have c25116 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25117 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25118 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_11
  simp only [← c25116, ← c25117, ← c25118] at e_396_11
  have hr := e_396_11
  linear_combination hr

theorem publicBatchWrapper86_f7575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 51) = a (.wire 30 75) * a (.virt 6106) := by
  have c25119 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25120 := (publicBatchWrapper86_copies785 a h).1
  have c25121 := (publicBatchWrapper86_copies785 a h).2.1
  have e_396_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_12
  simp only [← c25119, ← c25120, ← c25121] at e_396_12
  have hr := e_396_12
  linear_combination hr

theorem publicBatchWrapper86_f7576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 55) = a (.wire 30 75) * a (.virt 6107) := by
  have c25122 := (publicBatchWrapper86_copies785 a h).2.2.1
  have c25123 := (publicBatchWrapper86_copies785 a h).2.2.2.1
  have c25124 := (publicBatchWrapper86_copies785 a h).2.2.2.2.1
  have e_396_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_13
  simp only [← c25122, ← c25123, ← c25124] at e_396_13
  have hr := e_396_13
  linear_combination hr

theorem publicBatchWrapper86_f7577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 59) = a (.wire 30 75) * a (.virt 6108) := by
  have c25125 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.1
  have c25126 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.1
  have c25127 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.1
  have e_396_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_14
  simp only [← c25125, ← c25126, ← c25127] at e_396_14
  have hr := e_396_14
  linear_combination hr

theorem publicBatchWrapper86_f7578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 63) = a (.wire 30 75) * a (.virt 6109) := by
  have c25128 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.1
  have c25129 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.1
  have c25130 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_396_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_15
  simp only [← c25128, ← c25129, ← c25130] at e_396_15
  have hr := e_396_15
  linear_combination hr

theorem publicBatchWrapper86_f7579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 67) = a (.wire 30 75) * a (.virt 6110) := by
  have c25131 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25132 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25133 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_16
  simp only [← c25131, ← c25132, ← c25133] at e_396_16
  have hr := e_396_16
  linear_combination hr

theorem publicBatchWrapper86_f7580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 71) = a (.wire 30 75) * a (.virt 6111) := by
  have c25134 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25135 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25136 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_17
  simp only [← c25134, ← c25135, ← c25136] at e_396_17
  have hr := e_396_17
  linear_combination hr

theorem publicBatchWrapper86_f7581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 75) = a (.wire 30 75) * a (.virt 6112) := by
  have c25137 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25138 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25139 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_18
  simp only [← c25137, ← c25138, ← c25139] at e_396_18
  have hr := e_396_18
  linear_combination hr

theorem publicBatchWrapper86_f7582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 79) = a (.wire 30 75) * a (.virt 6113) := by
  have c25140 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25141 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25142 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_19
  simp only [← c25140, ← c25141, ← c25142] at e_396_19
  have hr := e_396_19
  linear_combination hr

theorem publicBatchWrapper86_f7583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 3) = a (.wire 30 75) * a (.virt 6114) := by
  have c25143 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25144 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25145 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_0
  simp only [← c25143, ← c25144, ← c25145] at e_397_0
  have hr := e_397_0
  linear_combination hr

theorem publicBatchWrapper86_f7584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 7) = a (.wire 30 75) * a (.virt 6115) := by
  have c25146 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25147 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25148 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_1
  simp only [← c25146, ← c25147, ← c25148] at e_397_1
  have hr := e_397_1
  linear_combination hr

theorem publicBatchWrapper86_f7585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 11) = a (.wire 30 75) * a (.virt 6116) := by
  have c25149 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25150 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25151 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_397_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_2
  simp only [← c25149, ← c25150, ← c25151] at e_397_2
  have hr := e_397_2
  linear_combination hr

theorem publicBatchWrapper86_f7586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 15) = a (.wire 30 75) * a (.virt 6117) := by
  have c25152 := (publicBatchWrapper86_copies786 a h).1
  have c25153 := (publicBatchWrapper86_copies786 a h).2.1
  have c25154 := (publicBatchWrapper86_copies786 a h).2.2.1
  have e_397_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_3
  simp only [← c25152, ← c25153, ← c25154] at e_397_3
  have hr := e_397_3
  linear_combination hr

theorem publicBatchWrapper86_f7587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 19) = a (.wire 30 75) * a (.virt 6118) := by
  have c25155 := (publicBatchWrapper86_copies786 a h).2.2.2.1
  have c25156 := (publicBatchWrapper86_copies786 a h).2.2.2.2.1
  have c25157 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.1
  have e_397_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_4
  simp only [← c25155, ← c25156, ← c25157] at e_397_4
  have hr := e_397_4
  linear_combination hr

theorem publicBatchWrapper86_f7588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 23) = a (.wire 30 75) * a (.virt 6119) := by
  have c25158 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.1
  have c25159 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.1
  have c25160 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.1
  have e_397_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_5
  simp only [← c25158, ← c25159, ← c25160] at e_397_5
  have hr := e_397_5
  linear_combination hr

theorem publicBatchWrapper86_f7589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 27) = a (.wire 30 75) * a (.virt 6120) := by
  have c25161 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.1
  have c25162 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25163 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_6
  simp only [← c25161, ← c25162, ← c25163] at e_397_6
  have hr := e_397_6
  linear_combination hr

theorem publicBatchWrapper86_f7590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 31) = a (.wire 30 75) * a (.virt 6121) := by
  have c25164 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25165 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25166 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_7
  simp only [← c25164, ← c25165, ← c25166] at e_397_7
  have hr := e_397_7
  linear_combination hr

theorem publicBatchWrapper86_f7591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 35) = a (.wire 30 75) * a (.virt 6122) := by
  have c25167 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25168 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25169 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_8
  simp only [← c25167, ← c25168, ← c25169] at e_397_8
  have hr := e_397_8
  linear_combination hr

theorem publicBatchWrapper86_f7592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 39) = a (.wire 30 75) * a (.virt 6123) := by
  have c25170 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25171 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25172 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_9
  simp only [← c25170, ← c25171, ← c25172] at e_397_9
  have hr := e_397_9
  linear_combination hr

theorem publicBatchWrapper86_f7593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 43) = a (.wire 30 75) * a (.virt 6124) := by
  have c25173 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25174 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25175 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_10
  simp only [← c25173, ← c25174, ← c25175] at e_397_10
  have hr := e_397_10
  linear_combination hr

theorem publicBatchWrapper86_f7594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 47) = a (.wire 30 75) * a (.virt 6125) := by
  have c25176 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25177 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25178 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_11
  simp only [← c25176, ← c25177, ← c25178] at e_397_11
  have hr := e_397_11
  linear_combination hr

theorem publicBatchWrapper86_f7595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 51) = a (.wire 30 75) * a (.virt 6126) := by
  have c25179 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25180 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25181 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_12
  simp only [← c25179, ← c25180, ← c25181] at e_397_12
  have hr := e_397_12
  linear_combination hr

theorem publicBatchWrapper86_f7596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 55) = a (.wire 30 75) * a (.virt 6127) := by
  have c25182 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25183 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25184 := (publicBatchWrapper86_copies787 a h).1
  have e_397_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_13
  simp only [← c25182, ← c25183, ← c25184] at e_397_13
  have hr := e_397_13
  linear_combination hr

theorem publicBatchWrapper86_f7597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 59) = a (.wire 30 75) * a (.virt 6128) := by
  have c25185 := (publicBatchWrapper86_copies787 a h).2.1
  have c25186 := (publicBatchWrapper86_copies787 a h).2.2.1
  have c25187 := (publicBatchWrapper86_copies787 a h).2.2.2.1
  have e_397_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_14
  simp only [← c25185, ← c25186, ← c25187] at e_397_14
  have hr := e_397_14
  linear_combination hr

theorem publicBatchWrapper86_f7598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 63) = a (.wire 30 75) * a (.virt 6129) := by
  have c25188 := (publicBatchWrapper86_copies787 a h).2.2.2.2.1
  have c25189 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.1
  have c25190 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.1
  have e_397_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_15
  simp only [← c25188, ← c25189, ← c25190] at e_397_15
  have hr := e_397_15
  linear_combination hr

theorem publicBatchWrapper86_f7599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 67) = a (.wire 30 75) * a (.virt 6130) := by
  have c25191 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.1
  have c25192 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.1
  have c25193 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.1
  have e_397_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_16
  simp only [← c25191, ← c25192, ← c25193] at e_397_16
  have hr := e_397_16
  linear_combination hr

theorem publicBatchWrapper86_f7600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 71) = a (.wire 30 75) * a (.virt 6131) := by
  have c25194 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25195 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25196 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_17
  simp only [← c25194, ← c25195, ← c25196] at e_397_17
  have hr := e_397_17
  linear_combination hr

theorem publicBatchWrapper86_f7601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 75) = a (.wire 30 75) * a (.virt 6132) := by
  have c25197 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25198 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25199 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_18
  simp only [← c25197, ← c25198, ← c25199] at e_397_18
  have hr := e_397_18
  linear_combination hr

theorem publicBatchWrapper86_f7602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 79) = a (.wire 30 75) * a (.virt 6133) := by
  have c25200 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25201 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25202 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_19
  simp only [← c25200, ← c25201, ← c25202] at e_397_19
  have hr := e_397_19
  linear_combination hr

theorem publicBatchWrapper86_f7603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 3) = a (.wire 30 75) * a (.virt 6134) := by
  have c25203 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25204 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25205 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_0
  simp only [← c25203, ← c25204, ← c25205] at e_398_0
  have hr := e_398_0
  linear_combination hr

theorem publicBatchWrapper86_f7604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 7) = a (.wire 30 75) * a (.virt 6135) := by
  have c25206 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25207 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25208 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_1
  simp only [← c25206, ← c25207, ← c25208] at e_398_1
  have hr := e_398_1
  linear_combination hr

theorem publicBatchWrapper86_f7605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 11) = a (.wire 30 75) * a (.virt 6136) := by
  have c25209 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25210 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25211 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_2
  simp only [← c25209, ← c25210, ← c25211] at e_398_2
  have hr := e_398_2
  linear_combination hr

theorem publicBatchWrapper86_f7606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 15) = a (.wire 30 75) * a (.virt 6137) := by
  have c25212 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25213 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25214 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_3
  simp only [← c25212, ← c25213, ← c25214] at e_398_3
  have hr := e_398_3
  linear_combination hr

theorem publicBatchWrapper86_f7607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 19) = a (.wire 30 75) * a (.virt 6138) := by
  have c25215 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25216 := (publicBatchWrapper86_copies788 a h).1
  have c25217 := (publicBatchWrapper86_copies788 a h).2.1
  have e_398_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_4
  simp only [← c25215, ← c25216, ← c25217] at e_398_4
  have hr := e_398_4
  linear_combination hr

theorem publicBatchWrapper86_f7608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 23) = a (.wire 30 75) * a (.virt 6139) := by
  have c25218 := (publicBatchWrapper86_copies788 a h).2.2.1
  have c25219 := (publicBatchWrapper86_copies788 a h).2.2.2.1
  have c25220 := (publicBatchWrapper86_copies788 a h).2.2.2.2.1
  have e_398_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_5
  simp only [← c25218, ← c25219, ← c25220] at e_398_5
  have hr := e_398_5
  linear_combination hr

theorem publicBatchWrapper86_f7609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 27) = a (.wire 30 75) * a (.virt 6140) := by
  have c25221 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.1
  have c25222 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.1
  have c25223 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.1
  have e_398_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_6
  simp only [← c25221, ← c25222, ← c25223] at e_398_6
  have hr := e_398_6
  linear_combination hr

theorem publicBatchWrapper86_f7610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 31) = a (.wire 30 75) * a (.virt 6141) := by
  have c25224 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.1
  have c25225 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.1
  have c25226 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_398_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_7
  simp only [← c25224, ← c25225, ← c25226] at e_398_7
  have hr := e_398_7
  linear_combination hr

theorem publicBatchWrapper86_f7611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 35) = a (.wire 30 75) * a (.virt 6142) := by
  have c25227 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25228 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25229 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_8
  simp only [← c25227, ← c25228, ← c25229] at e_398_8
  have hr := e_398_8
  linear_combination hr

theorem publicBatchWrapper86_f7612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 39) = a (.wire 30 75) * a (.virt 6143) := by
  have c25230 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25231 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25232 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_9
  simp only [← c25230, ← c25231, ← c25232] at e_398_9
  have hr := e_398_9
  linear_combination hr

theorem publicBatchWrapper86_f7613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 43) = a (.wire 30 75) * a (.virt 6144) := by
  have c25233 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25234 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25235 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_10
  simp only [← c25233, ← c25234, ← c25235] at e_398_10
  have hr := e_398_10
  linear_combination hr

theorem publicBatchWrapper86_f7614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 47) = a (.wire 30 75) * a (.virt 6145) := by
  have c25236 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25237 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25238 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_11
  simp only [← c25236, ← c25237, ← c25238] at e_398_11
  have hr := e_398_11
  linear_combination hr

theorem publicBatchWrapper86_f7615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 51) = a (.wire 30 75) * a (.virt 6146) := by
  have c25239 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25240 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25241 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_12
  simp only [← c25239, ← c25240, ← c25241] at e_398_12
  have hr := e_398_12
  linear_combination hr

theorem publicBatchWrapper86_f7616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 55) = a (.wire 30 75) * a (.virt 6147) := by
  have c25242 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25243 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25244 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_13
  simp only [← c25242, ← c25243, ← c25244] at e_398_13
  have hr := e_398_13
  linear_combination hr

theorem publicBatchWrapper86_f7617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 59) = a (.wire 30 75) * a (.virt 6148) := by
  have c25245 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25246 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25247 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_398_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_14
  simp only [← c25245, ← c25246, ← c25247] at e_398_14
  have hr := e_398_14
  linear_combination hr

theorem publicBatchWrapper86_f7618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 63) = a (.wire 30 75) * a (.virt 6149) := by
  have c25248 := (publicBatchWrapper86_copies789 a h).1
  have c25249 := (publicBatchWrapper86_copies789 a h).2.1
  have c25250 := (publicBatchWrapper86_copies789 a h).2.2.1
  have e_398_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_15
  simp only [← c25248, ← c25249, ← c25250] at e_398_15
  have hr := e_398_15
  linear_combination hr

theorem publicBatchWrapper86_f7619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 67) = a (.wire 30 75) * a (.virt 6150) := by
  have c25251 := (publicBatchWrapper86_copies789 a h).2.2.2.1
  have c25252 := (publicBatchWrapper86_copies789 a h).2.2.2.2.1
  have c25253 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.1
  have e_398_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_16
  simp only [← c25251, ← c25252, ← c25253] at e_398_16
  have hr := e_398_16
  linear_combination hr

theorem publicBatchWrapper86_f7620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 71) = a (.wire 30 75) * a (.virt 6151) := by
  have c25254 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.1
  have c25255 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.1
  have c25256 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.1
  have e_398_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_17
  simp only [← c25254, ← c25255, ← c25256] at e_398_17
  have hr := e_398_17
  linear_combination hr

theorem publicBatchWrapper86_f7621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 75) = a (.wire 30 75) * a (.virt 6152) := by
  have c25257 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.1
  have c25258 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25259 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_18
  simp only [← c25257, ← c25258, ← c25259] at e_398_18
  have hr := e_398_18
  linear_combination hr

theorem publicBatchWrapper86_f7622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 79) = a (.wire 30 75) * a (.virt 6153) := by
  have c25260 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25261 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25262 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_19
  simp only [← c25260, ← c25261, ← c25262] at e_398_19
  have hr := e_398_19
  linear_combination hr

theorem publicBatchWrapper86_f7623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 3) = a (.wire 30 75) * a (.virt 6154) := by
  have c25263 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25264 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25265 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_0
  simp only [← c25263, ← c25264, ← c25265] at e_399_0
  have hr := e_399_0
  linear_combination hr

theorem publicBatchWrapper86_f7624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 7) = a (.wire 30 75) * a (.virt 6155) := by
  have c25266 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25267 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25268 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_1
  simp only [← c25266, ← c25267, ← c25268] at e_399_1
  have hr := e_399_1
  linear_combination hr

theorem publicBatchWrapper86_f7625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 11) = a (.wire 30 75) * a (.virt 6156) := by
  have c25269 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25270 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25271 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_2
  simp only [← c25269, ← c25270, ← c25271] at e_399_2
  have hr := e_399_2
  linear_combination hr

theorem publicBatchWrapper86_f7626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 15) = a (.wire 30 75) * a (.virt 6157) := by
  have c25272 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25273 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25274 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_3
  simp only [← c25272, ← c25273, ← c25274] at e_399_3
  have hr := e_399_3
  linear_combination hr

theorem publicBatchWrapper86_f7627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 19) = a (.wire 30 75) * a (.virt 6158) := by
  have c25275 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25276 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25277 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_4
  simp only [← c25275, ← c25276, ← c25277] at e_399_4
  have hr := e_399_4
  linear_combination hr

theorem publicBatchWrapper86_f7628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 23) = a (.wire 30 75) * a (.virt 6159) := by
  have c25278 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25279 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25280 := (publicBatchWrapper86_copies790 a h).1
  have e_399_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_5
  simp only [← c25278, ← c25279, ← c25280] at e_399_5
  have hr := e_399_5
  linear_combination hr

theorem publicBatchWrapper86_f7629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 27) = a (.wire 30 75) * a (.virt 6160) := by
  have c25281 := (publicBatchWrapper86_copies790 a h).2.1
  have c25282 := (publicBatchWrapper86_copies790 a h).2.2.1
  have c25283 := (publicBatchWrapper86_copies790 a h).2.2.2.1
  have e_399_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_6
  simp only [← c25281, ← c25282, ← c25283] at e_399_6
  have hr := e_399_6
  linear_combination hr

theorem publicBatchWrapper86_f7630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 31) = a (.wire 30 75) * a (.virt 6161) := by
  have c25284 := (publicBatchWrapper86_copies790 a h).2.2.2.2.1
  have c25285 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.1
  have c25286 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.1
  have e_399_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_7
  simp only [← c25284, ← c25285, ← c25286] at e_399_7
  have hr := e_399_7
  linear_combination hr

theorem publicBatchWrapper86_f7631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 35) = a (.wire 30 75) * a (.virt 6162) := by
  have c25287 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.1
  have c25288 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.1
  have c25289 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.1
  have e_399_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_8
  simp only [← c25287, ← c25288, ← c25289] at e_399_8
  have hr := e_399_8
  linear_combination hr

theorem publicBatchWrapper86_f7632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 39) = a (.wire 30 75) * a (.virt 6163) := by
  have c25290 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25291 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25292 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_9
  simp only [← c25290, ← c25291, ← c25292] at e_399_9
  have hr := e_399_9
  linear_combination hr

theorem publicBatchWrapper86_f7633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 43) = a (.wire 30 75) * a (.virt 6164) := by
  have c25293 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25294 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25295 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_10
  simp only [← c25293, ← c25294, ← c25295] at e_399_10
  have hr := e_399_10
  linear_combination hr

theorem publicBatchWrapper86_f7634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 47) = a (.wire 30 75) * a (.virt 6165) := by
  have c25296 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25297 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25298 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_11
  simp only [← c25296, ← c25297, ← c25298] at e_399_11
  have hr := e_399_11
  linear_combination hr

theorem publicBatchWrapper86_f7635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 51) = a (.wire 30 75) * a (.virt 6166) := by
  have c25299 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25300 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25301 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_12
  simp only [← c25299, ← c25300, ← c25301] at e_399_12
  have hr := e_399_12
  linear_combination hr

theorem publicBatchWrapper86_f7636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 55) = a (.wire 30 75) * a (.virt 6167) := by
  have c25302 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25303 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25304 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_13
  simp only [← c25302, ← c25303, ← c25304] at e_399_13
  have hr := e_399_13
  linear_combination hr

theorem publicBatchWrapper86_f7637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 59) = a (.wire 30 75) * a (.virt 6168) := by
  have c25305 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25306 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25307 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_14
  simp only [← c25305, ← c25306, ← c25307] at e_399_14
  have hr := e_399_14
  linear_combination hr

theorem publicBatchWrapper86_f7638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 63) = a (.wire 30 75) * a (.virt 6169) := by
  have c25308 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25309 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25310 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_15
  simp only [← c25308, ← c25309, ← c25310] at e_399_15
  have hr := e_399_15
  linear_combination hr

theorem publicBatchWrapper86_f7639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 67) = a (.wire 32 31) * a (.virt 6210) := by
  have c25311 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25312 := (publicBatchWrapper86_copies791 a h).1
  have c25313 := (publicBatchWrapper86_copies791 a h).2.1
  have e_399_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_16
  simp only [← c25311, ← c25312, ← c25313] at e_399_16
  have hr := e_399_16
  linear_combination hr

theorem publicBatchWrapper86_f7640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 71) = a (.wire 32 31) * a (.virt 6211) := by
  have c25314 := (publicBatchWrapper86_copies791 a h).2.2.1
  have c25315 := (publicBatchWrapper86_copies791 a h).2.2.2.1
  have c25316 := (publicBatchWrapper86_copies791 a h).2.2.2.2.1
  have e_399_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_17
  simp only [← c25314, ← c25315, ← c25316] at e_399_17
  have hr := e_399_17
  linear_combination hr

theorem publicBatchWrapper86_f7641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 75) = a (.wire 32 31) * a (.virt 6212) := by
  have c25317 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.1
  have c25318 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.1
  have c25319 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.1
  have e_399_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_18
  simp only [← c25317, ← c25318, ← c25319] at e_399_18
  have hr := e_399_18
  linear_combination hr

theorem publicBatchWrapper86_f7642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 79) = a (.wire 32 31) * a (.virt 6213) := by
  have c25320 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.1
  have c25321 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.1
  have c25322 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_399_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_19
  simp only [← c25320, ← c25321, ← c25322] at e_399_19
  have hr := e_399_19
  linear_combination hr

theorem publicBatchWrapper86_f7643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 3) = a (.wire 32 31) * a (.virt 6214) := by
  have c25323 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25324 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25325 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_0
  simp only [← c25323, ← c25324, ← c25325] at e_400_0
  have hr := e_400_0
  linear_combination hr

theorem publicBatchWrapper86_f7644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 7) = a (.wire 32 31) * a (.virt 6215) := by
  have c25326 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25327 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25328 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_1
  simp only [← c25326, ← c25327, ← c25328] at e_400_1
  have hr := e_400_1
  linear_combination hr

theorem publicBatchWrapper86_f7645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 11) = a (.wire 32 31) * a (.virt 6216) := by
  have c25329 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25330 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25331 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_2
  simp only [← c25329, ← c25330, ← c25331] at e_400_2
  have hr := e_400_2
  linear_combination hr

theorem publicBatchWrapper86_f7646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 15) = a (.wire 32 31) * a (.virt 6217) := by
  have c25332 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25333 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25334 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_3
  simp only [← c25332, ← c25333, ← c25334] at e_400_3
  have hr := e_400_3
  linear_combination hr

theorem publicBatchWrapper86_f7647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 19) = a (.wire 32 31) * a (.virt 6218) := by
  have c25335 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25336 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25337 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_4
  simp only [← c25335, ← c25336, ← c25337] at e_400_4
  have hr := e_400_4
  linear_combination hr

theorem publicBatchWrapper86_f7648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 23) = a (.wire 32 31) * a (.virt 6219) := by
  have c25338 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25339 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25340 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_5
  simp only [← c25338, ← c25339, ← c25340] at e_400_5
  have hr := e_400_5
  linear_combination hr

theorem publicBatchWrapper86_f7649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 27) = a (.wire 32 31) * a (.virt 6220) := by
  have c25341 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25342 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25343 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_400_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_6
  simp only [← c25341, ← c25342, ← c25343] at e_400_6
  have hr := e_400_6
  linear_combination hr

theorem publicBatchWrapper86_f7650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 31) = a (.wire 32 31) * a (.virt 6221) := by
  have c25344 := (publicBatchWrapper86_copies792 a h).1
  have c25345 := (publicBatchWrapper86_copies792 a h).2.1
  have c25346 := (publicBatchWrapper86_copies792 a h).2.2.1
  have e_400_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_7
  simp only [← c25344, ← c25345, ← c25346] at e_400_7
  have hr := e_400_7
  linear_combination hr

theorem publicBatchWrapper86_f7651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 35) = a (.wire 32 31) * a (.virt 6222) := by
  have c25347 := (publicBatchWrapper86_copies792 a h).2.2.2.1
  have c25348 := (publicBatchWrapper86_copies792 a h).2.2.2.2.1
  have c25349 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.1
  have e_400_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_8
  simp only [← c25347, ← c25348, ← c25349] at e_400_8
  have hr := e_400_8
  linear_combination hr

theorem publicBatchWrapper86_f7652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 39) = a (.wire 32 31) * a (.virt 6223) := by
  have c25350 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.1
  have c25351 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.1
  have c25352 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.1
  have e_400_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_9
  simp only [← c25350, ← c25351, ← c25352] at e_400_9
  have hr := e_400_9
  linear_combination hr

theorem publicBatchWrapper86_f7653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 43) = a (.wire 32 31) * a (.virt 6224) := by
  have c25353 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.1
  have c25354 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25355 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_10
  simp only [← c25353, ← c25354, ← c25355] at e_400_10
  have hr := e_400_10
  linear_combination hr

theorem publicBatchWrapper86_f7654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 47) = a (.wire 32 31) * a (.virt 6225) := by
  have c25356 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25357 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25358 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_11
  simp only [← c25356, ← c25357, ← c25358] at e_400_11
  have hr := e_400_11
  linear_combination hr

theorem publicBatchWrapper86_f7655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 51) = a (.wire 32 31) * a (.virt 6226) := by
  have c25359 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25360 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25361 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_12
  simp only [← c25359, ← c25360, ← c25361] at e_400_12
  have hr := e_400_12
  linear_combination hr

theorem publicBatchWrapper86_f7656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 55) = a (.wire 32 31) * a (.virt 6227) := by
  have c25362 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25363 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25364 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_13
  simp only [← c25362, ← c25363, ← c25364] at e_400_13
  have hr := e_400_13
  linear_combination hr

theorem publicBatchWrapper86_f7657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 59) = a (.wire 32 31) * a (.virt 6228) := by
  have c25365 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25366 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25367 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_14
  simp only [← c25365, ← c25366, ← c25367] at e_400_14
  have hr := e_400_14
  linear_combination hr

theorem publicBatchWrapper86_f7658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 63) = a (.wire 32 31) * a (.virt 6229) := by
  have c25368 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25369 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25370 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_15
  simp only [← c25368, ← c25369, ← c25370] at e_400_15
  have hr := e_400_15
  linear_combination hr

theorem publicBatchWrapper86_f7659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 67) = a (.wire 32 31) * a (.virt 6230) := by
  have c25371 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25372 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25373 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_16
  simp only [← c25371, ← c25372, ← c25373] at e_400_16
  have hr := e_400_16
  linear_combination hr

theorem publicBatchWrapper86_f7660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 71) = a (.wire 32 31) * a (.virt 6231) := by
  have c25374 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25375 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25376 := (publicBatchWrapper86_copies793 a h).1
  have e_400_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_17
  simp only [← c25374, ← c25375, ← c25376] at e_400_17
  have hr := e_400_17
  linear_combination hr

theorem publicBatchWrapper86_f7661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 75) = a (.wire 32 31) * a (.virt 6232) := by
  have c25377 := (publicBatchWrapper86_copies793 a h).2.1
  have c25378 := (publicBatchWrapper86_copies793 a h).2.2.1
  have c25379 := (publicBatchWrapper86_copies793 a h).2.2.2.1
  have e_400_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_18
  simp only [← c25377, ← c25378, ← c25379] at e_400_18
  have hr := e_400_18
  linear_combination hr

theorem publicBatchWrapper86_f7662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 79) = a (.wire 32 31) * a (.virt 6233) := by
  have c25380 := (publicBatchWrapper86_copies793 a h).2.2.2.2.1
  have c25381 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.1
  have c25382 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.1
  have e_400_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_19
  simp only [← c25380, ← c25381, ← c25382] at e_400_19
  have hr := e_400_19
  linear_combination hr

theorem publicBatchWrapper86_f7663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 3) = a (.wire 32 31) * a (.virt 6234) := by
  have c25383 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.1
  have c25384 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.1
  have c25385 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.1
  have e_401_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_0
  simp only [← c25383, ← c25384, ← c25385] at e_401_0
  have hr := e_401_0
  linear_combination hr

theorem publicBatchWrapper86_f7664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 7) = a (.wire 32 31) * a (.virt 6235) := by
  have c25386 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25387 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25388 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_1
  simp only [← c25386, ← c25387, ← c25388] at e_401_1
  have hr := e_401_1
  linear_combination hr

theorem publicBatchWrapper86_f7665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 11) = a (.wire 32 31) * a (.virt 6236) := by
  have c25389 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25390 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25391 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_2
  simp only [← c25389, ← c25390, ← c25391] at e_401_2
  have hr := e_401_2
  linear_combination hr

theorem publicBatchWrapper86_f7666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 15) = a (.wire 32 31) * a (.virt 6237) := by
  have c25392 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25393 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25394 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_3
  simp only [← c25392, ← c25393, ← c25394] at e_401_3
  have hr := e_401_3
  linear_combination hr

theorem publicBatchWrapper86_f7667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 19) = a (.wire 32 31) * a (.virt 6238) := by
  have c25395 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25396 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25397 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_4
  simp only [← c25395, ← c25396, ← c25397] at e_401_4
  have hr := e_401_4
  linear_combination hr

theorem publicBatchWrapper86_f7668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 23) = a (.wire 32 31) * a (.virt 6239) := by
  have c25398 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25399 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25400 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_5
  simp only [← c25398, ← c25399, ← c25400] at e_401_5
  have hr := e_401_5
  linear_combination hr

theorem publicBatchWrapper86_f7669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 27) = a (.wire 32 31) * a (.virt 6240) := by
  have c25401 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25402 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25403 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_6
  simp only [← c25401, ← c25402, ← c25403] at e_401_6
  have hr := e_401_6
  linear_combination hr

theorem publicBatchWrapper86_f7670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 31) = a (.wire 32 31) * a (.virt 6241) := by
  have c25404 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25405 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25406 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_7
  simp only [← c25404, ← c25405, ← c25406] at e_401_7
  have hr := e_401_7
  linear_combination hr

theorem publicBatchWrapper86_f7671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 35) = a (.wire 32 31) * a (.virt 6242) := by
  have c25407 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25408 := (publicBatchWrapper86_copies794 a h).1
  have c25409 := (publicBatchWrapper86_copies794 a h).2.1
  have e_401_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_8
  simp only [← c25407, ← c25408, ← c25409] at e_401_8
  have hr := e_401_8
  linear_combination hr

theorem publicBatchWrapper86_f7672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 39) = a (.wire 32 31) * a (.virt 6243) := by
  have c25410 := (publicBatchWrapper86_copies794 a h).2.2.1
  have c25411 := (publicBatchWrapper86_copies794 a h).2.2.2.1
  have c25412 := (publicBatchWrapper86_copies794 a h).2.2.2.2.1
  have e_401_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_9
  simp only [← c25410, ← c25411, ← c25412] at e_401_9
  have hr := e_401_9
  linear_combination hr

theorem publicBatchWrapper86_f7673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 43) = a (.wire 32 31) * a (.virt 6244) := by
  have c25413 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.1
  have c25414 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.1
  have c25415 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.1
  have e_401_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_10
  simp only [← c25413, ← c25414, ← c25415] at e_401_10
  have hr := e_401_10
  linear_combination hr

theorem publicBatchWrapper86_f7674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 47) = a (.wire 32 31) * a (.virt 6245) := by
  have c25416 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.1
  have c25417 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.1
  have c25418 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_401_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_11
  simp only [← c25416, ← c25417, ← c25418] at e_401_11
  have hr := e_401_11
  linear_combination hr

theorem publicBatchWrapper86_f7675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 51) = a (.wire 32 31) * a (.virt 6246) := by
  have c25419 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25420 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25421 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_12
  simp only [← c25419, ← c25420, ← c25421] at e_401_12
  have hr := e_401_12
  linear_combination hr

theorem publicBatchWrapper86_f7676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 55) = a (.wire 32 31) * a (.virt 6247) := by
  have c25422 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25423 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25424 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_13
  simp only [← c25422, ← c25423, ← c25424] at e_401_13
  have hr := e_401_13
  linear_combination hr

theorem publicBatchWrapper86_f7677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 59) = a (.wire 32 31) * a (.virt 6248) := by
  have c25425 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25426 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25427 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_14
  simp only [← c25425, ← c25426, ← c25427] at e_401_14
  have hr := e_401_14
  linear_combination hr

theorem publicBatchWrapper86_f7678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 63) = a (.wire 32 31) * a (.virt 6249) := by
  have c25428 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25429 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25430 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_15
  simp only [← c25428, ← c25429, ← c25430] at e_401_15
  have hr := e_401_15
  linear_combination hr

theorem publicBatchWrapper86_f7679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 67) = a (.wire 32 31) * a (.virt 6250) := by
  have c25431 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25432 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25433 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_16
  simp only [← c25431, ← c25432, ← c25433] at e_401_16
  have hr := e_401_16
  linear_combination hr

theorem publicBatchWrapper86_f7680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 71) = a (.wire 32 31) * a (.virt 6251) := by
  have c25434 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25435 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25436 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_17
  simp only [← c25434, ← c25435, ← c25436] at e_401_17
  have hr := e_401_17
  linear_combination hr

theorem publicBatchWrapper86_f7681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 75) = a (.wire 32 31) * a (.virt 6252) := by
  have c25437 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25438 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25439 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_401_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_18
  simp only [← c25437, ← c25438, ← c25439] at e_401_18
  have hr := e_401_18
  linear_combination hr

theorem publicBatchWrapper86_f7682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 79) = a (.wire 32 31) * a (.virt 6253) := by
  have c25440 := (publicBatchWrapper86_copies795 a h).1
  have c25441 := (publicBatchWrapper86_copies795 a h).2.1
  have c25442 := (publicBatchWrapper86_copies795 a h).2.2.1
  have e_401_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_19
  simp only [← c25440, ← c25441, ← c25442] at e_401_19
  have hr := e_401_19
  linear_combination hr

theorem publicBatchWrapper86_f7683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 3) = a (.wire 32 31) * a (.virt 6254) := by
  have c25443 := (publicBatchWrapper86_copies795 a h).2.2.2.1
  have c25444 := (publicBatchWrapper86_copies795 a h).2.2.2.2.1
  have c25445 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.1
  have e_402_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_0
  simp only [← c25443, ← c25444, ← c25445] at e_402_0
  have hr := e_402_0
  linear_combination hr

theorem publicBatchWrapper86_f7684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 7) = a (.wire 32 31) * a (.virt 6255) := by
  have c25446 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.1
  have c25447 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.1
  have c25448 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.1
  have e_402_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_1
  simp only [← c25446, ← c25447, ← c25448] at e_402_1
  have hr := e_402_1
  linear_combination hr

theorem publicBatchWrapper86_f7685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 11) = a (.wire 32 31) * a (.virt 6256) := by
  have c25449 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.1
  have c25450 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25451 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_2
  simp only [← c25449, ← c25450, ← c25451] at e_402_2
  have hr := e_402_2
  linear_combination hr

theorem publicBatchWrapper86_f7686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 15) = a (.wire 32 31) * a (.virt 6257) := by
  have c25452 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25453 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25454 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_3
  simp only [← c25452, ← c25453, ← c25454] at e_402_3
  have hr := e_402_3
  linear_combination hr

theorem publicBatchWrapper86_f7687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 19) = a (.wire 32 31) * a (.virt 6258) := by
  have c25455 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25456 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25457 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_4
  simp only [← c25455, ← c25456, ← c25457] at e_402_4
  have hr := e_402_4
  linear_combination hr

theorem publicBatchWrapper86_f7688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 23) = a (.wire 32 31) * a (.virt 6259) := by
  have c25458 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25459 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25460 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_5
  simp only [← c25458, ← c25459, ← c25460] at e_402_5
  have hr := e_402_5
  linear_combination hr

theorem publicBatchWrapper86_f7689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 27) = a (.wire 32 31) * a (.virt 6260) := by
  have c25461 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25462 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25463 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_6
  simp only [← c25461, ← c25462, ← c25463] at e_402_6
  have hr := e_402_6
  linear_combination hr

theorem publicBatchWrapper86_f7690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 31) = a (.wire 32 31) * a (.virt 6261) := by
  have c25464 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25465 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25466 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_7
  simp only [← c25464, ← c25465, ← c25466] at e_402_7
  have hr := e_402_7
  linear_combination hr

theorem publicBatchWrapper86_f7691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 35) = a (.wire 32 31) * a (.virt 6262) := by
  have c25467 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25468 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25469 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_8
  simp only [← c25467, ← c25468, ← c25469] at e_402_8
  have hr := e_402_8
  linear_combination hr

theorem publicBatchWrapper86_f7692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 39) = a (.wire 32 31) * a (.virt 6263) := by
  have c25470 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25471 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25472 := (publicBatchWrapper86_copies796 a h).1
  have e_402_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_9
  simp only [← c25470, ← c25471, ← c25472] at e_402_9
  have hr := e_402_9
  linear_combination hr

theorem publicBatchWrapper86_f7693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 43) = a (.wire 32 31) * a (.virt 6264) := by
  have c25473 := (publicBatchWrapper86_copies796 a h).2.1
  have c25474 := (publicBatchWrapper86_copies796 a h).2.2.1
  have c25475 := (publicBatchWrapper86_copies796 a h).2.2.2.1
  have e_402_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_10
  simp only [← c25473, ← c25474, ← c25475] at e_402_10
  have hr := e_402_10
  linear_combination hr

theorem publicBatchWrapper86_f7694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 47) = a (.wire 32 31) * a (.virt 6265) := by
  have c25476 := (publicBatchWrapper86_copies796 a h).2.2.2.2.1
  have c25477 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.1
  have c25478 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.1
  have e_402_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_11
  simp only [← c25476, ← c25477, ← c25478] at e_402_11
  have hr := e_402_11
  linear_combination hr

theorem publicBatchWrapper86_f7695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 51) = a (.wire 32 31) * a (.virt 6266) := by
  have c25479 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.1
  have c25480 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.1
  have c25481 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.1
  have e_402_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_12
  simp only [← c25479, ← c25480, ← c25481] at e_402_12
  have hr := e_402_12
  linear_combination hr

theorem publicBatchWrapper86_f7696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 55) = a (.wire 32 31) * a (.virt 6267) := by
  have c25482 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25483 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25484 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_13
  simp only [← c25482, ← c25483, ← c25484] at e_402_13
  have hr := e_402_13
  linear_combination hr

theorem publicBatchWrapper86_f7697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 59) = a (.wire 32 31) * a (.virt 6268) := by
  have c25485 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25486 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25487 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_14
  simp only [← c25485, ← c25486, ← c25487] at e_402_14
  have hr := e_402_14
  linear_combination hr

theorem publicBatchWrapper86_f7698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 63) = a (.wire 32 31) * a (.virt 6269) := by
  have c25488 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25489 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25490 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_15
  simp only [← c25488, ← c25489, ← c25490] at e_402_15
  have hr := e_402_15
  linear_combination hr

theorem publicBatchWrapper86_f7699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 67) = a (.wire 32 31) * a (.virt 6270) := by
  have c25491 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25492 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25493 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_16
  simp only [← c25491, ← c25492, ← c25493] at e_402_16
  have hr := e_402_16
  linear_combination hr

theorem publicBatchWrapper86_f7700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 71) = a (.wire 32 31) * a (.virt 6271) := by
  have c25494 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25495 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25496 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_17
  simp only [← c25494, ← c25495, ← c25496] at e_402_17
  have hr := e_402_17
  linear_combination hr

theorem publicBatchWrapper86_f7701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 75) = a (.wire 32 31) * a (.virt 6272) := by
  have c25497 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25498 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25499 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_18
  simp only [← c25497, ← c25498, ← c25499] at e_402_18
  have hr := e_402_18
  linear_combination hr

theorem publicBatchWrapper86_f7702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 79) = a (.wire 32 31) * a (.virt 6273) := by
  have c25500 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25501 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25502 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_19
  simp only [← c25500, ← c25501, ← c25502] at e_402_19
  have hr := e_402_19
  linear_combination hr

theorem publicBatchWrapper86_f7703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 3) = a (.wire 32 31) * a (.virt 6274) := by
  have c25503 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25504 := (publicBatchWrapper86_copies797 a h).1
  have c25505 := (publicBatchWrapper86_copies797 a h).2.1
  have e_403_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_0
  simp only [← c25503, ← c25504, ← c25505] at e_403_0
  have hr := e_403_0
  linear_combination hr

theorem publicBatchWrapper86_f7704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 7) = a (.wire 32 31) * a (.virt 6275) := by
  have c25506 := (publicBatchWrapper86_copies797 a h).2.2.1
  have c25507 := (publicBatchWrapper86_copies797 a h).2.2.2.1
  have c25508 := (publicBatchWrapper86_copies797 a h).2.2.2.2.1
  have e_403_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_1
  simp only [← c25506, ← c25507, ← c25508] at e_403_1
  have hr := e_403_1
  linear_combination hr

theorem publicBatchWrapper86_f7705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 11) = a (.wire 32 31) * a (.virt 6276) := by
  have c25509 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.1
  have c25510 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.1
  have c25511 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.1
  have e_403_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_2
  simp only [← c25509, ← c25510, ← c25511] at e_403_2
  have hr := e_403_2
  linear_combination hr

theorem publicBatchWrapper86_f7706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 15) = a (.wire 32 31) * a (.virt 6277) := by
  have c25512 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.1
  have c25513 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.1
  have c25514 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_403_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_3
  simp only [← c25512, ← c25513, ← c25514] at e_403_3
  have hr := e_403_3
  linear_combination hr

theorem publicBatchWrapper86_f7707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 19) = a (.wire 32 31) * a (.virt 6278) := by
  have c25515 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25516 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25517 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_4
  simp only [← c25515, ← c25516, ← c25517] at e_403_4
  have hr := e_403_4
  linear_combination hr

theorem publicBatchWrapper86_f7708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 23) = a (.wire 32 31) * a (.virt 6279) := by
  have c25518 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25519 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25520 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_5
  simp only [← c25518, ← c25519, ← c25520] at e_403_5
  have hr := e_403_5
  linear_combination hr

theorem publicBatchWrapper86_f7709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 27) = a (.wire 32 31) * a (.virt 6280) := by
  have c25521 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25522 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25523 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_6
  simp only [← c25521, ← c25522, ← c25523] at e_403_6
  have hr := e_403_6
  linear_combination hr

theorem publicBatchWrapper86_f7710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 31) = a (.wire 32 31) * a (.virt 6281) := by
  have c25524 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25525 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25526 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_7
  simp only [← c25524, ← c25525, ← c25526] at e_403_7
  have hr := e_403_7
  linear_combination hr

end Plonky2Spec.Generated
