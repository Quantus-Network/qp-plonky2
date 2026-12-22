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

theorem publicBatchWrapper86_f8711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 35) = a (.wire 48 47) * a (.virt 9431) := by
  have c28527 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28528 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28529 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_8
  simp only [← c28527, ← c28528, ← c28529] at e_453_8
  have hr := e_453_8
  linear_combination hr

theorem publicBatchWrapper86_f8712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 39) = a (.wire 48 47) * a (.virt 9432) := by
  have c28530 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28531 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28532 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_9
  simp only [← c28530, ← c28531, ← c28532] at e_453_9
  have hr := e_453_9
  linear_combination hr

theorem publicBatchWrapper86_f8713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 43) = a (.wire 48 47) * a (.virt 9433) := by
  have c28533 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28534 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28535 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_10
  simp only [← c28533, ← c28534, ← c28535] at e_453_10
  have hr := e_453_10
  linear_combination hr

theorem publicBatchWrapper86_f8714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 47) = a (.wire 48 47) * a (.virt 9434) := by
  have c28536 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28537 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28538 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_11
  simp only [← c28536, ← c28537, ← c28538] at e_453_11
  have hr := e_453_11
  linear_combination hr

theorem publicBatchWrapper86_f8715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 51) = a (.wire 48 47) * a (.virt 9436) := by
  have c28539 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28540 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28541 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_12
  simp only [← c28539, ← c28540, ← c28541] at e_453_12
  have hr := e_453_12
  linear_combination hr

theorem publicBatchWrapper86_f8716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 55) = a (.wire 48 47) * a (.virt 9437) := by
  have c28542 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28543 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28544 := (publicBatchWrapper86_copies892 a h).1
  have e_453_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_13
  simp only [← c28542, ← c28543, ← c28544] at e_453_13
  have hr := e_453_13
  linear_combination hr

theorem publicBatchWrapper86_f8717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 59) = a (.wire 48 47) * a (.virt 9438) := by
  have c28545 := (publicBatchWrapper86_copies892 a h).2.1
  have c28546 := (publicBatchWrapper86_copies892 a h).2.2.1
  have c28547 := (publicBatchWrapper86_copies892 a h).2.2.2.1
  have e_453_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_14
  simp only [← c28545, ← c28546, ← c28547] at e_453_14
  have hr := e_453_14
  linear_combination hr

theorem publicBatchWrapper86_f8718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 63) = a (.wire 48 47) * a (.virt 9439) := by
  have c28548 := (publicBatchWrapper86_copies892 a h).2.2.2.2.1
  have c28549 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.1
  have c28550 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.1
  have e_453_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_15
  simp only [← c28548, ← c28549, ← c28550] at e_453_15
  have hr := e_453_15
  linear_combination hr

theorem publicBatchWrapper86_f8719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 67) = a (.wire 48 47) * a (.virt 9441) := by
  have c28551 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.1
  have c28552 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.1
  have c28553 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.1
  have e_453_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_16
  simp only [← c28551, ← c28552, ← c28553] at e_453_16
  have hr := e_453_16
  linear_combination hr

theorem publicBatchWrapper86_f8720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 71) = a (.wire 48 47) * a (.virt 9442) := by
  have c28554 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28555 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28556 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_17
  simp only [← c28554, ← c28555, ← c28556] at e_453_17
  have hr := e_453_17
  linear_combination hr

theorem publicBatchWrapper86_f8721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 75) = a (.wire 48 47) * a (.virt 9443) := by
  have c28557 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28558 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28559 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_18
  simp only [← c28557, ← c28558, ← c28559] at e_453_18
  have hr := e_453_18
  linear_combination hr

theorem publicBatchWrapper86_f8722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 79) = a (.wire 48 47) * a (.virt 9444) := by
  have c28560 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28561 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28562 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_19
  simp only [← c28560, ← c28561, ← c28562] at e_453_19
  have hr := e_453_19
  linear_combination hr

theorem publicBatchWrapper86_f8723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 3) = a (.wire 48 47) * a (.virt 9446) := by
  have c28563 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28564 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28565 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_0
  simp only [← c28563, ← c28564, ← c28565] at e_454_0
  have hr := e_454_0
  linear_combination hr

theorem publicBatchWrapper86_f8724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 7) = a (.wire 48 47) * a (.virt 9447) := by
  have c28566 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28567 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28568 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_1
  simp only [← c28566, ← c28567, ← c28568] at e_454_1
  have hr := e_454_1
  linear_combination hr

theorem publicBatchWrapper86_f8725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 11) = a (.wire 48 47) * a (.virt 9448) := by
  have c28569 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28570 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28571 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_2
  simp only [← c28569, ← c28570, ← c28571] at e_454_2
  have hr := e_454_2
  linear_combination hr

theorem publicBatchWrapper86_f8726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 15) = a (.wire 48 47) * a (.virt 9449) := by
  have c28572 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28573 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28574 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_3
  simp only [← c28572, ← c28573, ← c28574] at e_454_3
  have hr := e_454_3
  linear_combination hr

theorem publicBatchWrapper86_f8727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 19) = a (.wire 48 47) * a (.virt 9451) := by
  have c28575 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28576 := (publicBatchWrapper86_copies893 a h).1
  have c28577 := (publicBatchWrapper86_copies893 a h).2.1
  have e_454_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_4
  simp only [← c28575, ← c28576, ← c28577] at e_454_4
  have hr := e_454_4
  linear_combination hr

theorem publicBatchWrapper86_f8728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 23) = a (.wire 48 47) * a (.virt 9452) := by
  have c28578 := (publicBatchWrapper86_copies893 a h).2.2.1
  have c28579 := (publicBatchWrapper86_copies893 a h).2.2.2.1
  have c28580 := (publicBatchWrapper86_copies893 a h).2.2.2.2.1
  have e_454_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_5
  simp only [← c28578, ← c28579, ← c28580] at e_454_5
  have hr := e_454_5
  linear_combination hr

theorem publicBatchWrapper86_f8729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 27) = a (.wire 48 47) * a (.virt 9453) := by
  have c28581 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.1
  have c28582 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.1
  have c28583 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.1
  have e_454_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_6
  simp only [← c28581, ← c28582, ← c28583] at e_454_6
  have hr := e_454_6
  linear_combination hr

theorem publicBatchWrapper86_f8730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 31) = a (.wire 48 47) * a (.virt 9454) := by
  have c28584 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.1
  have c28585 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.1
  have c28586 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_454_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_7
  simp only [← c28584, ← c28585, ← c28586] at e_454_7
  have hr := e_454_7
  linear_combination hr

theorem publicBatchWrapper86_f8731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 35) = a (.wire 48 47) * a (.virt 9456) := by
  have c28587 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28588 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28589 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_8
  simp only [← c28587, ← c28588, ← c28589] at e_454_8
  have hr := e_454_8
  linear_combination hr

theorem publicBatchWrapper86_f8732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 39) = a (.wire 48 47) * a (.virt 9457) := by
  have c28590 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28591 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28592 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_9
  simp only [← c28590, ← c28591, ← c28592] at e_454_9
  have hr := e_454_9
  linear_combination hr

theorem publicBatchWrapper86_f8733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 43) = a (.wire 48 47) * a (.virt 9458) := by
  have c28593 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28594 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28595 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_10
  simp only [← c28593, ← c28594, ← c28595] at e_454_10
  have hr := e_454_10
  linear_combination hr

theorem publicBatchWrapper86_f8734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 47) = a (.wire 48 47) * a (.virt 9459) := by
  have c28596 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28597 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28598 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_11
  simp only [← c28596, ← c28597, ← c28598] at e_454_11
  have hr := e_454_11
  linear_combination hr

theorem publicBatchWrapper86_f8735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 51) = a (.wire 48 47) * a (.virt 9461) := by
  have c28599 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28600 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28601 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_12
  simp only [← c28599, ← c28600, ← c28601] at e_454_12
  have hr := e_454_12
  linear_combination hr

theorem publicBatchWrapper86_f8736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 55) = a (.wire 48 47) * a (.virt 9462) := by
  have c28602 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28603 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28604 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_13
  simp only [← c28602, ← c28603, ← c28604] at e_454_13
  have hr := e_454_13
  linear_combination hr

theorem publicBatchWrapper86_f8737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 59) = a (.wire 48 47) * a (.virt 9463) := by
  have c28605 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28606 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28607 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_454_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_14
  simp only [← c28605, ← c28606, ← c28607] at e_454_14
  have hr := e_454_14
  linear_combination hr

theorem publicBatchWrapper86_f8738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 63) = a (.wire 48 47) * a (.virt 9464) := by
  have c28608 := (publicBatchWrapper86_copies894 a h).1
  have c28609 := (publicBatchWrapper86_copies894 a h).2.1
  have c28610 := (publicBatchWrapper86_copies894 a h).2.2.1
  have e_454_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_15
  simp only [← c28608, ← c28609, ← c28610] at e_454_15
  have hr := e_454_15
  linear_combination hr

theorem publicBatchWrapper86_f8739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 67) = a (.wire 48 47) * a (.virt 9466) := by
  have c28611 := (publicBatchWrapper86_copies894 a h).2.2.2.1
  have c28612 := (publicBatchWrapper86_copies894 a h).2.2.2.2.1
  have c28613 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.1
  have e_454_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_16
  simp only [← c28611, ← c28612, ← c28613] at e_454_16
  have hr := e_454_16
  linear_combination hr

theorem publicBatchWrapper86_f8740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 71) = a (.wire 48 47) * a (.virt 9467) := by
  have c28614 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.1
  have c28615 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.1
  have c28616 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.1
  have e_454_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_17
  simp only [← c28614, ← c28615, ← c28616] at e_454_17
  have hr := e_454_17
  linear_combination hr

theorem publicBatchWrapper86_f8741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 75) = a (.wire 48 47) * a (.virt 9468) := by
  have c28617 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.1
  have c28618 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28619 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_18
  simp only [← c28617, ← c28618, ← c28619] at e_454_18
  have hr := e_454_18
  linear_combination hr

theorem publicBatchWrapper86_f8742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 79) = a (.wire 48 47) * a (.virt 9469) := by
  have c28620 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28621 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28622 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_19
  simp only [← c28620, ← c28621, ← c28622] at e_454_19
  have hr := e_454_19
  linear_combination hr

theorem publicBatchWrapper86_f8743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 3) = a (.wire 48 47) * a (.virt 9471) := by
  have c28623 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28624 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28625 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_0
  simp only [← c28623, ← c28624, ← c28625] at e_455_0
  have hr := e_455_0
  linear_combination hr

theorem publicBatchWrapper86_f8744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 7) = a (.wire 48 47) * a (.virt 9472) := by
  have c28626 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28627 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28628 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_1
  simp only [← c28626, ← c28627, ← c28628] at e_455_1
  have hr := e_455_1
  linear_combination hr

theorem publicBatchWrapper86_f8745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 11) = a (.wire 48 47) * a (.virt 9473) := by
  have c28629 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28630 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28631 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_2
  simp only [← c28629, ← c28630, ← c28631] at e_455_2
  have hr := e_455_2
  linear_combination hr

theorem publicBatchWrapper86_f8746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 15) = a (.wire 48 47) * a (.virt 9474) := by
  have c28632 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28633 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28634 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_3
  simp only [← c28632, ← c28633, ← c28634] at e_455_3
  have hr := e_455_3
  linear_combination hr

theorem publicBatchWrapper86_f8747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 19) = a (.wire 48 47) * a (.virt 9476) := by
  have c28635 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28636 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28637 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_4
  simp only [← c28635, ← c28636, ← c28637] at e_455_4
  have hr := e_455_4
  linear_combination hr

theorem publicBatchWrapper86_f8748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 23) = a (.wire 48 47) * a (.virt 9477) := by
  have c28638 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28639 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28640 := (publicBatchWrapper86_copies895 a h).1
  have e_455_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_5
  simp only [← c28638, ← c28639, ← c28640] at e_455_5
  have hr := e_455_5
  linear_combination hr

theorem publicBatchWrapper86_f8749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 27) = a (.wire 48 47) * a (.virt 9478) := by
  have c28641 := (publicBatchWrapper86_copies895 a h).2.1
  have c28642 := (publicBatchWrapper86_copies895 a h).2.2.1
  have c28643 := (publicBatchWrapper86_copies895 a h).2.2.2.1
  have e_455_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_6
  simp only [← c28641, ← c28642, ← c28643] at e_455_6
  have hr := e_455_6
  linear_combination hr

theorem publicBatchWrapper86_f8750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 31) = a (.wire 48 47) * a (.virt 9479) := by
  have c28644 := (publicBatchWrapper86_copies895 a h).2.2.2.2.1
  have c28645 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.1
  have c28646 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.1
  have e_455_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_7
  simp only [← c28644, ← c28645, ← c28646] at e_455_7
  have hr := e_455_7
  linear_combination hr

theorem publicBatchWrapper86_f8751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 35) = a (.wire 48 47) * a (.virt 9481) := by
  have c28647 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.1
  have c28648 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.1
  have c28649 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.1
  have e_455_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_8
  simp only [← c28647, ← c28648, ← c28649] at e_455_8
  have hr := e_455_8
  linear_combination hr

theorem publicBatchWrapper86_f8752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 39) = a (.wire 48 47) * a (.virt 9482) := by
  have c28650 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28651 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28652 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_9
  simp only [← c28650, ← c28651, ← c28652] at e_455_9
  have hr := e_455_9
  linear_combination hr

theorem publicBatchWrapper86_f8753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 43) = a (.wire 48 47) * a (.virt 9483) := by
  have c28653 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28654 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28655 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_10
  simp only [← c28653, ← c28654, ← c28655] at e_455_10
  have hr := e_455_10
  linear_combination hr

theorem publicBatchWrapper86_f8754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 47) = a (.wire 48 47) * a (.virt 9484) := by
  have c28656 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28657 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28658 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_11
  simp only [← c28656, ← c28657, ← c28658] at e_455_11
  have hr := e_455_11
  linear_combination hr

theorem publicBatchWrapper86_f8755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 51) = a (.wire 48 47) * a (.virt 9486) := by
  have c28659 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28660 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28661 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_12
  simp only [← c28659, ← c28660, ← c28661] at e_455_12
  have hr := e_455_12
  linear_combination hr

theorem publicBatchWrapper86_f8756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 55) = a (.wire 48 47) * a (.virt 9487) := by
  have c28662 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28663 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28664 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_13
  simp only [← c28662, ← c28663, ← c28664] at e_455_13
  have hr := e_455_13
  linear_combination hr

theorem publicBatchWrapper86_f8757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 59) = a (.wire 48 47) * a (.virt 9488) := by
  have c28665 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28666 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28667 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_14
  simp only [← c28665, ← c28666, ← c28667] at e_455_14
  have hr := e_455_14
  linear_combination hr

theorem publicBatchWrapper86_f8758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 63) = a (.wire 48 47) * a (.virt 9489) := by
  have c28668 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28669 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28670 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_15
  simp only [← c28668, ← c28669, ← c28670] at e_455_15
  have hr := e_455_15
  linear_combination hr

theorem publicBatchWrapper86_f8759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 67) = a (.wire 48 47) * a (.virt 9491) := by
  have c28671 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28672 := (publicBatchWrapper86_copies896 a h).1
  have c28673 := (publicBatchWrapper86_copies896 a h).2.1
  have e_455_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_16
  simp only [← c28671, ← c28672, ← c28673] at e_455_16
  have hr := e_455_16
  linear_combination hr

theorem publicBatchWrapper86_f8760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 71) = a (.wire 48 47) * a (.virt 9492) := by
  have c28674 := (publicBatchWrapper86_copies896 a h).2.2.1
  have c28675 := (publicBatchWrapper86_copies896 a h).2.2.2.1
  have c28676 := (publicBatchWrapper86_copies896 a h).2.2.2.2.1
  have e_455_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_17
  simp only [← c28674, ← c28675, ← c28676] at e_455_17
  have hr := e_455_17
  linear_combination hr

theorem publicBatchWrapper86_f8761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 75) = a (.wire 48 47) * a (.virt 9493) := by
  have c28677 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.1
  have c28678 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.1
  have c28679 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.1
  have e_455_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_18
  simp only [← c28677, ← c28678, ← c28679] at e_455_18
  have hr := e_455_18
  linear_combination hr

theorem publicBatchWrapper86_f8762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 79) = a (.wire 48 47) * a (.virt 9494) := by
  have c28680 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.1
  have c28681 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.1
  have c28682 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_455_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_19
  simp only [← c28680, ← c28681, ← c28682] at e_455_19
  have hr := e_455_19
  linear_combination hr

theorem publicBatchWrapper86_f8763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 3) = a (.wire 48 47) * a (.virt 9496) := by
  have c28683 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28684 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28685 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_0
  simp only [← c28683, ← c28684, ← c28685] at e_456_0
  have hr := e_456_0
  linear_combination hr

theorem publicBatchWrapper86_f8764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 7) = a (.wire 48 47) * a (.virt 9497) := by
  have c28686 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28687 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28688 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_1
  simp only [← c28686, ← c28687, ← c28688] at e_456_1
  have hr := e_456_1
  linear_combination hr

theorem publicBatchWrapper86_f8765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 11) = a (.wire 48 47) * a (.virt 9498) := by
  have c28689 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28690 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28691 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_2
  simp only [← c28689, ← c28690, ← c28691] at e_456_2
  have hr := e_456_2
  linear_combination hr

theorem publicBatchWrapper86_f8766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 15) = a (.wire 48 47) * a (.virt 9499) := by
  have c28692 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28693 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28694 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_3
  simp only [← c28692, ← c28693, ← c28694] at e_456_3
  have hr := e_456_3
  linear_combination hr

theorem publicBatchWrapper86_f8767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 19) = a (.wire 48 47) * a (.virt 9501) := by
  have c28695 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28696 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28697 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_4
  simp only [← c28695, ← c28696, ← c28697] at e_456_4
  have hr := e_456_4
  linear_combination hr

theorem publicBatchWrapper86_f8768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 23) = a (.wire 48 47) * a (.virt 9502) := by
  have c28698 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28699 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28700 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_5
  simp only [← c28698, ← c28699, ← c28700] at e_456_5
  have hr := e_456_5
  linear_combination hr

theorem publicBatchWrapper86_f8769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 27) = a (.wire 48 47) * a (.virt 9503) := by
  have c28701 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28702 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28703 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_456_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_6
  simp only [← c28701, ← c28702, ← c28703] at e_456_6
  have hr := e_456_6
  linear_combination hr

theorem publicBatchWrapper86_f8770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 31) = a (.wire 48 47) * a (.virt 9504) := by
  have c28704 := (publicBatchWrapper86_copies897 a h).1
  have c28705 := (publicBatchWrapper86_copies897 a h).2.1
  have c28706 := (publicBatchWrapper86_copies897 a h).2.2.1
  have e_456_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_7
  simp only [← c28704, ← c28705, ← c28706] at e_456_7
  have hr := e_456_7
  linear_combination hr

theorem publicBatchWrapper86_f8771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 35) = a (.wire 48 47) * a (.virt 9506) := by
  have c28707 := (publicBatchWrapper86_copies897 a h).2.2.2.1
  have c28708 := (publicBatchWrapper86_copies897 a h).2.2.2.2.1
  have c28709 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.1
  have e_456_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_8
  simp only [← c28707, ← c28708, ← c28709] at e_456_8
  have hr := e_456_8
  linear_combination hr

theorem publicBatchWrapper86_f8772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 39) = a (.wire 48 47) * a (.virt 9507) := by
  have c28710 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.1
  have c28711 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.1
  have c28712 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.1
  have e_456_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_9
  simp only [← c28710, ← c28711, ← c28712] at e_456_9
  have hr := e_456_9
  linear_combination hr

theorem publicBatchWrapper86_f8773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 43) = a (.wire 48 47) * a (.virt 9508) := by
  have c28713 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.1
  have c28714 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28715 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_10
  simp only [← c28713, ← c28714, ← c28715] at e_456_10
  have hr := e_456_10
  linear_combination hr

theorem publicBatchWrapper86_f8774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 47) = a (.wire 48 47) * a (.virt 9509) := by
  have c28716 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28717 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28718 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_11
  simp only [← c28716, ← c28717, ← c28718] at e_456_11
  have hr := e_456_11
  linear_combination hr

theorem publicBatchWrapper86_f8775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 51) = a (.wire 48 47) * a (.virt 9511) := by
  have c28719 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28720 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28721 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_12
  simp only [← c28719, ← c28720, ← c28721] at e_456_12
  have hr := e_456_12
  linear_combination hr

theorem publicBatchWrapper86_f8776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 55) = a (.wire 48 47) * a (.virt 9512) := by
  have c28722 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28723 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28724 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_13
  simp only [← c28722, ← c28723, ← c28724] at e_456_13
  have hr := e_456_13
  linear_combination hr

theorem publicBatchWrapper86_f8777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 59) = a (.wire 48 47) * a (.virt 9513) := by
  have c28725 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28726 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28727 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_14
  simp only [← c28725, ← c28726, ← c28727] at e_456_14
  have hr := e_456_14
  linear_combination hr

theorem publicBatchWrapper86_f8778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 63) = a (.wire 48 47) * a (.virt 9514) := by
  have c28728 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28729 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28730 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_15
  simp only [← c28728, ← c28729, ← c28730] at e_456_15
  have hr := e_456_15
  linear_combination hr

theorem publicBatchWrapper86_f8779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 67) = a (.wire 48 47) * a (.virt 9516) := by
  have c28731 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28732 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28733 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_16
  simp only [← c28731, ← c28732, ← c28733] at e_456_16
  have hr := e_456_16
  linear_combination hr

theorem publicBatchWrapper86_f8780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 71) = a (.wire 48 47) * a (.virt 9517) := by
  have c28734 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28735 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28736 := (publicBatchWrapper86_copies898 a h).1
  have e_456_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_17
  simp only [← c28734, ← c28735, ← c28736] at e_456_17
  have hr := e_456_17
  linear_combination hr

theorem publicBatchWrapper86_f8781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 75) = a (.wire 48 47) * a (.virt 9518) := by
  have c28737 := (publicBatchWrapper86_copies898 a h).2.1
  have c28738 := (publicBatchWrapper86_copies898 a h).2.2.1
  have c28739 := (publicBatchWrapper86_copies898 a h).2.2.2.1
  have e_456_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_18
  simp only [← c28737, ← c28738, ← c28739] at e_456_18
  have hr := e_456_18
  linear_combination hr

theorem publicBatchWrapper86_f8782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 79) = a (.wire 48 47) * a (.virt 9519) := by
  have c28740 := (publicBatchWrapper86_copies898 a h).2.2.2.2.1
  have c28741 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.1
  have c28742 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.1
  have e_456_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_19
  simp only [← c28740, ← c28741, ← c28742] at e_456_19
  have hr := e_456_19
  linear_combination hr

theorem publicBatchWrapper86_f8783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 3) = a (.wire 48 47) * a (.virt 9521) := by
  have c28743 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.1
  have c28744 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.1
  have c28745 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.1
  have e_457_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_0
  simp only [← c28743, ← c28744, ← c28745] at e_457_0
  have hr := e_457_0
  linear_combination hr

theorem publicBatchWrapper86_f8784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 7) = a (.wire 48 47) * a (.virt 9522) := by
  have c28746 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28747 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28748 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_1
  simp only [← c28746, ← c28747, ← c28748] at e_457_1
  have hr := e_457_1
  linear_combination hr

theorem publicBatchWrapper86_f8785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 11) = a (.wire 48 47) * a (.virt 9523) := by
  have c28749 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28750 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28751 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_2
  simp only [← c28749, ← c28750, ← c28751] at e_457_2
  have hr := e_457_2
  linear_combination hr

theorem publicBatchWrapper86_f8786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 15) = a (.wire 48 47) * a (.virt 9524) := by
  have c28752 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28753 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28754 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_3
  simp only [← c28752, ← c28753, ← c28754] at e_457_3
  have hr := e_457_3
  linear_combination hr

theorem publicBatchWrapper86_f8787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 19) = a (.wire 48 47) * a (.virt 9526) := by
  have c28755 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28756 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28757 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_4
  simp only [← c28755, ← c28756, ← c28757] at e_457_4
  have hr := e_457_4
  linear_combination hr

theorem publicBatchWrapper86_f8788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 23) = a (.wire 48 47) * a (.virt 9527) := by
  have c28758 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28759 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28760 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_5
  simp only [← c28758, ← c28759, ← c28760] at e_457_5
  have hr := e_457_5
  linear_combination hr

theorem publicBatchWrapper86_f8789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 27) = a (.wire 48 47) * a (.virt 9528) := by
  have c28761 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28762 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28763 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_6
  simp only [← c28761, ← c28762, ← c28763] at e_457_6
  have hr := e_457_6
  linear_combination hr

theorem publicBatchWrapper86_f8790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 31) = a (.wire 48 47) * a (.virt 9529) := by
  have c28764 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28765 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28766 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_7
  simp only [← c28764, ← c28765, ← c28766] at e_457_7
  have hr := e_457_7
  linear_combination hr

theorem publicBatchWrapper86_f8791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 35) = a (.wire 48 47) * a (.virt 9531) := by
  have c28767 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28768 := (publicBatchWrapper86_copies899 a h).1
  have c28769 := (publicBatchWrapper86_copies899 a h).2.1
  have e_457_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_8
  simp only [← c28767, ← c28768, ← c28769] at e_457_8
  have hr := e_457_8
  linear_combination hr

theorem publicBatchWrapper86_f8792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 39) = a (.wire 48 47) * a (.virt 9532) := by
  have c28770 := (publicBatchWrapper86_copies899 a h).2.2.1
  have c28771 := (publicBatchWrapper86_copies899 a h).2.2.2.1
  have c28772 := (publicBatchWrapper86_copies899 a h).2.2.2.2.1
  have e_457_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_9
  simp only [← c28770, ← c28771, ← c28772] at e_457_9
  have hr := e_457_9
  linear_combination hr

theorem publicBatchWrapper86_f8793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 43) = a (.wire 48 47) * a (.virt 9533) := by
  have c28773 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.1
  have c28774 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.1
  have c28775 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.1
  have e_457_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_10
  simp only [← c28773, ← c28774, ← c28775] at e_457_10
  have hr := e_457_10
  linear_combination hr

theorem publicBatchWrapper86_f8794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 47) = a (.wire 48 47) * a (.virt 9534) := by
  have c28776 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.1
  have c28777 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.1
  have c28778 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_457_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_11
  simp only [← c28776, ← c28777, ← c28778] at e_457_11
  have hr := e_457_11
  linear_combination hr

theorem publicBatchWrapper86_f8795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 51) = a (.wire 48 47) * a (.virt 9536) := by
  have c28779 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28780 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28781 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_12
  simp only [← c28779, ← c28780, ← c28781] at e_457_12
  have hr := e_457_12
  linear_combination hr

theorem publicBatchWrapper86_f8796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 55) = a (.wire 48 47) * a (.virt 9537) := by
  have c28782 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28783 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28784 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_13
  simp only [← c28782, ← c28783, ← c28784] at e_457_13
  have hr := e_457_13
  linear_combination hr

theorem publicBatchWrapper86_f8797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 59) = a (.wire 48 47) * a (.virt 9538) := by
  have c28785 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28786 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28787 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_14
  simp only [← c28785, ← c28786, ← c28787] at e_457_14
  have hr := e_457_14
  linear_combination hr

theorem publicBatchWrapper86_f8798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 63) = a (.wire 48 47) * a (.virt 9539) := by
  have c28788 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28789 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28790 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_15
  simp only [← c28788, ← c28789, ← c28790] at e_457_15
  have hr := e_457_15
  linear_combination hr

theorem publicBatchWrapper86_f8799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 67) = a (.wire 48 47) * a (.virt 9541) := by
  have c28791 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28792 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28793 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_16
  simp only [← c28791, ← c28792, ← c28793] at e_457_16
  have hr := e_457_16
  linear_combination hr

theorem publicBatchWrapper86_f8800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 71) = a (.wire 48 47) * a (.virt 9542) := by
  have c28794 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28795 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28796 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_17
  simp only [← c28794, ← c28795, ← c28796] at e_457_17
  have hr := e_457_17
  linear_combination hr

theorem publicBatchWrapper86_f8801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 75) = a (.wire 48 47) * a (.virt 9543) := by
  have c28797 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28798 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28799 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_457_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_18
  simp only [← c28797, ← c28798, ← c28799] at e_457_18
  have hr := e_457_18
  linear_combination hr

theorem publicBatchWrapper86_f8802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 79) = a (.wire 48 47) * a (.virt 9544) := by
  have c28800 := (publicBatchWrapper86_copies900 a h).1
  have c28801 := (publicBatchWrapper86_copies900 a h).2.1
  have c28802 := (publicBatchWrapper86_copies900 a h).2.2.1
  have e_457_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_19
  simp only [← c28800, ← c28801, ← c28802] at e_457_19
  have hr := e_457_19
  linear_combination hr

theorem publicBatchWrapper86_f8803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 3) = a (.wire 48 47) * a (.virt 9546) := by
  have c28803 := (publicBatchWrapper86_copies900 a h).2.2.2.1
  have c28804 := (publicBatchWrapper86_copies900 a h).2.2.2.2.1
  have c28805 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.1
  have e_458_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_0
  simp only [← c28803, ← c28804, ← c28805] at e_458_0
  have hr := e_458_0
  linear_combination hr

theorem publicBatchWrapper86_f8804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 7) = a (.wire 48 47) * a (.virt 9547) := by
  have c28806 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.1
  have c28807 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.1
  have c28808 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.1
  have e_458_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_1
  simp only [← c28806, ← c28807, ← c28808] at e_458_1
  have hr := e_458_1
  linear_combination hr

theorem publicBatchWrapper86_f8805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 11) = a (.wire 48 47) * a (.virt 9548) := by
  have c28809 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.1
  have c28810 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28811 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_2
  simp only [← c28809, ← c28810, ← c28811] at e_458_2
  have hr := e_458_2
  linear_combination hr

theorem publicBatchWrapper86_f8806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 15) = a (.wire 48 47) * a (.virt 9549) := by
  have c28812 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28813 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28814 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_3
  simp only [← c28812, ← c28813, ← c28814] at e_458_3
  have hr := e_458_3
  linear_combination hr

theorem publicBatchWrapper86_f8807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 19) = a (.wire 48 47) * a (.virt 9551) := by
  have c28815 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28816 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28817 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_4
  simp only [← c28815, ← c28816, ← c28817] at e_458_4
  have hr := e_458_4
  linear_combination hr

theorem publicBatchWrapper86_f8808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 23) = a (.wire 48 47) * a (.virt 9552) := by
  have c28818 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28819 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28820 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_5
  simp only [← c28818, ← c28819, ← c28820] at e_458_5
  have hr := e_458_5
  linear_combination hr

theorem publicBatchWrapper86_f8809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 27) = a (.wire 48 47) * a (.virt 9553) := by
  have c28821 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28822 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28823 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_6
  simp only [← c28821, ← c28822, ← c28823] at e_458_6
  have hr := e_458_6
  linear_combination hr

theorem publicBatchWrapper86_f8810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 31) = a (.wire 48 47) * a (.virt 9554) := by
  have c28824 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28825 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28826 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_7
  simp only [← c28824, ← c28825, ← c28826] at e_458_7
  have hr := e_458_7
  linear_combination hr

theorem publicBatchWrapper86_f8811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 35) = a (.wire 48 47) * a (.virt 9556) := by
  have c28827 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28828 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28829 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_8
  simp only [← c28827, ← c28828, ← c28829] at e_458_8
  have hr := e_458_8
  linear_combination hr

theorem publicBatchWrapper86_f8812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 39) = a (.wire 48 47) * a (.virt 9557) := by
  have c28830 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28831 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28832 := (publicBatchWrapper86_copies901 a h).1
  have e_458_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_9
  simp only [← c28830, ← c28831, ← c28832] at e_458_9
  have hr := e_458_9
  linear_combination hr

theorem publicBatchWrapper86_f8813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 43) = a (.wire 48 47) * a (.virt 9558) := by
  have c28833 := (publicBatchWrapper86_copies901 a h).2.1
  have c28834 := (publicBatchWrapper86_copies901 a h).2.2.1
  have c28835 := (publicBatchWrapper86_copies901 a h).2.2.2.1
  have e_458_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_10
  simp only [← c28833, ← c28834, ← c28835] at e_458_10
  have hr := e_458_10
  linear_combination hr

theorem publicBatchWrapper86_f8814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 47) = a (.wire 48 47) * a (.virt 9559) := by
  have c28836 := (publicBatchWrapper86_copies901 a h).2.2.2.2.1
  have c28837 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.1
  have c28838 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.1
  have e_458_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_11
  simp only [← c28836, ← c28837, ← c28838] at e_458_11
  have hr := e_458_11
  linear_combination hr

theorem publicBatchWrapper86_f8815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 51) = a (.wire 48 47) * a (.virt 9561) := by
  have c28839 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.1
  have c28840 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.1
  have c28841 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.1
  have e_458_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_12
  simp only [← c28839, ← c28840, ← c28841] at e_458_12
  have hr := e_458_12
  linear_combination hr

theorem publicBatchWrapper86_f8816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 55) = a (.wire 48 47) * a (.virt 9562) := by
  have c28842 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28843 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28844 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_13
  simp only [← c28842, ← c28843, ← c28844] at e_458_13
  have hr := e_458_13
  linear_combination hr

theorem publicBatchWrapper86_f8817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 59) = a (.wire 48 47) * a (.virt 9563) := by
  have c28845 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28846 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28847 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_14
  simp only [← c28845, ← c28846, ← c28847] at e_458_14
  have hr := e_458_14
  linear_combination hr

theorem publicBatchWrapper86_f8818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 63) = a (.wire 48 47) * a (.virt 9564) := by
  have c28848 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28849 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28850 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_15
  simp only [← c28848, ← c28849, ← c28850] at e_458_15
  have hr := e_458_15
  linear_combination hr

theorem publicBatchWrapper86_f8819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 67) = a (.wire 48 47) * a (.virt 9566) := by
  have c28851 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28852 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28853 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_16
  simp only [← c28851, ← c28852, ← c28853] at e_458_16
  have hr := e_458_16
  linear_combination hr

theorem publicBatchWrapper86_f8820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 71) = a (.wire 48 47) * a (.virt 9567) := by
  have c28854 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28855 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28856 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_17
  simp only [← c28854, ← c28855, ← c28856] at e_458_17
  have hr := e_458_17
  linear_combination hr

theorem publicBatchWrapper86_f8821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 75) = a (.wire 48 47) * a (.virt 9568) := by
  have c28857 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28858 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28859 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_18
  simp only [← c28857, ← c28858, ← c28859] at e_458_18
  have hr := e_458_18
  linear_combination hr

theorem publicBatchWrapper86_f8822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 79) = a (.wire 48 47) * a (.virt 9569) := by
  have c28860 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28861 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28862 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_19
  simp only [← c28860, ← c28861, ← c28862] at e_458_19
  have hr := e_458_19
  linear_combination hr

theorem publicBatchWrapper86_f8823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 3) = a (.wire 50 3) * a (.virt 9611) := by
  have c28863 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28864 := (publicBatchWrapper86_copies902 a h).1
  have c28865 := (publicBatchWrapper86_copies902 a h).2.1
  have e_459_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_0
  simp only [← c28863, ← c28864, ← c28865] at e_459_0
  have hr := e_459_0
  linear_combination hr

theorem publicBatchWrapper86_f8824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 7) = a (.wire 50 3) * a (.virt 9612) := by
  have c28866 := (publicBatchWrapper86_copies902 a h).2.2.1
  have c28867 := (publicBatchWrapper86_copies902 a h).2.2.2.1
  have c28868 := (publicBatchWrapper86_copies902 a h).2.2.2.2.1
  have e_459_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_1
  simp only [← c28866, ← c28867, ← c28868] at e_459_1
  have hr := e_459_1
  linear_combination hr

theorem publicBatchWrapper86_f8825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 11) = a (.wire 50 3) * a (.virt 9613) := by
  have c28869 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.1
  have c28870 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.1
  have c28871 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.1
  have e_459_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_2
  simp only [← c28869, ← c28870, ← c28871] at e_459_2
  have hr := e_459_2
  linear_combination hr

theorem publicBatchWrapper86_f8826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 15) = a (.wire 50 3) * a (.virt 9614) := by
  have c28872 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.1
  have c28873 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.1
  have c28874 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_459_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_3
  simp only [← c28872, ← c28873, ← c28874] at e_459_3
  have hr := e_459_3
  linear_combination hr

theorem publicBatchWrapper86_f8827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 19) = a (.wire 50 3) * a (.virt 9616) := by
  have c28875 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28876 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28877 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_4
  simp only [← c28875, ← c28876, ← c28877] at e_459_4
  have hr := e_459_4
  linear_combination hr

theorem publicBatchWrapper86_f8828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 23) = a (.wire 50 3) * a (.virt 9617) := by
  have c28878 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28879 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28880 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_5
  simp only [← c28878, ← c28879, ← c28880] at e_459_5
  have hr := e_459_5
  linear_combination hr

theorem publicBatchWrapper86_f8829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 27) = a (.wire 50 3) * a (.virt 9618) := by
  have c28881 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28882 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28883 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_6
  simp only [← c28881, ← c28882, ← c28883] at e_459_6
  have hr := e_459_6
  linear_combination hr

theorem publicBatchWrapper86_f8830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 31) = a (.wire 50 3) * a (.virt 9619) := by
  have c28884 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28885 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28886 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_7
  simp only [← c28884, ← c28885, ← c28886] at e_459_7
  have hr := e_459_7
  linear_combination hr

theorem publicBatchWrapper86_f8831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 35) = a (.wire 50 3) * a (.virt 9621) := by
  have c28887 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28888 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28889 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_8
  simp only [← c28887, ← c28888, ← c28889] at e_459_8
  have hr := e_459_8
  linear_combination hr

theorem publicBatchWrapper86_f8832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 39) = a (.wire 50 3) * a (.virt 9622) := by
  have c28890 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28891 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28892 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_9
  simp only [← c28890, ← c28891, ← c28892] at e_459_9
  have hr := e_459_9
  linear_combination hr

theorem publicBatchWrapper86_f8833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 43) = a (.wire 50 3) * a (.virt 9623) := by
  have c28893 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28894 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28895 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_459_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_10
  simp only [← c28893, ← c28894, ← c28895] at e_459_10
  have hr := e_459_10
  linear_combination hr

theorem publicBatchWrapper86_f8834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 47) = a (.wire 50 3) * a (.virt 9624) := by
  have c28896 := (publicBatchWrapper86_copies903 a h).1
  have c28897 := (publicBatchWrapper86_copies903 a h).2.1
  have c28898 := (publicBatchWrapper86_copies903 a h).2.2.1
  have e_459_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_11
  simp only [← c28896, ← c28897, ← c28898] at e_459_11
  have hr := e_459_11
  linear_combination hr

theorem publicBatchWrapper86_f8835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 51) = a (.wire 50 3) * a (.virt 9626) := by
  have c28899 := (publicBatchWrapper86_copies903 a h).2.2.2.1
  have c28900 := (publicBatchWrapper86_copies903 a h).2.2.2.2.1
  have c28901 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.1
  have e_459_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_12
  simp only [← c28899, ← c28900, ← c28901] at e_459_12
  have hr := e_459_12
  linear_combination hr

theorem publicBatchWrapper86_f8836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 55) = a (.wire 50 3) * a (.virt 9627) := by
  have c28902 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.1
  have c28903 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.1
  have c28904 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.1
  have e_459_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_13
  simp only [← c28902, ← c28903, ← c28904] at e_459_13
  have hr := e_459_13
  linear_combination hr

theorem publicBatchWrapper86_f8837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 59) = a (.wire 50 3) * a (.virt 9628) := by
  have c28905 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.1
  have c28906 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28907 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_14
  simp only [← c28905, ← c28906, ← c28907] at e_459_14
  have hr := e_459_14
  linear_combination hr

theorem publicBatchWrapper86_f8838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 63) = a (.wire 50 3) * a (.virt 9629) := by
  have c28908 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28909 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28910 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_15
  simp only [← c28908, ← c28909, ← c28910] at e_459_15
  have hr := e_459_15
  linear_combination hr

theorem publicBatchWrapper86_f8839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 67) = a (.wire 50 3) * a (.virt 9631) := by
  have c28911 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28912 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28913 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_16
  simp only [← c28911, ← c28912, ← c28913] at e_459_16
  have hr := e_459_16
  linear_combination hr

theorem publicBatchWrapper86_f8840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 71) = a (.wire 50 3) * a (.virt 9632) := by
  have c28914 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28915 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28916 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_17
  simp only [← c28914, ← c28915, ← c28916] at e_459_17
  have hr := e_459_17
  linear_combination hr

theorem publicBatchWrapper86_f8841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 75) = a (.wire 50 3) * a (.virt 9633) := by
  have c28917 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28918 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28919 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_18
  simp only [← c28917, ← c28918, ← c28919] at e_459_18
  have hr := e_459_18
  linear_combination hr

theorem publicBatchWrapper86_f8842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 79) = a (.wire 50 3) * a (.virt 9634) := by
  have c28920 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28921 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28922 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_19
  simp only [← c28920, ← c28921, ← c28922] at e_459_19
  have hr := e_459_19
  linear_combination hr

theorem publicBatchWrapper86_f8843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 3) = a (.wire 50 3) * a (.virt 9636) := by
  have c28923 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28924 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28925 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_0
  simp only [← c28923, ← c28924, ← c28925] at e_460_0
  have hr := e_460_0
  linear_combination hr

theorem publicBatchWrapper86_f8844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 7) = a (.wire 50 3) * a (.virt 9637) := by
  have c28926 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28927 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28928 := (publicBatchWrapper86_copies904 a h).1
  have e_460_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_1
  simp only [← c28926, ← c28927, ← c28928] at e_460_1
  have hr := e_460_1
  linear_combination hr

theorem publicBatchWrapper86_f8845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 11) = a (.wire 50 3) * a (.virt 9638) := by
  have c28929 := (publicBatchWrapper86_copies904 a h).2.1
  have c28930 := (publicBatchWrapper86_copies904 a h).2.2.1
  have c28931 := (publicBatchWrapper86_copies904 a h).2.2.2.1
  have e_460_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_2
  simp only [← c28929, ← c28930, ← c28931] at e_460_2
  have hr := e_460_2
  linear_combination hr

theorem publicBatchWrapper86_f8846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 15) = a (.wire 50 3) * a (.virt 9639) := by
  have c28932 := (publicBatchWrapper86_copies904 a h).2.2.2.2.1
  have c28933 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.1
  have c28934 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.1
  have e_460_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_3
  simp only [← c28932, ← c28933, ← c28934] at e_460_3
  have hr := e_460_3
  linear_combination hr

theorem publicBatchWrapper86_f8847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 19) = a (.wire 50 3) * a (.virt 9641) := by
  have c28935 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.1
  have c28936 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.1
  have c28937 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.1
  have e_460_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_4
  simp only [← c28935, ← c28936, ← c28937] at e_460_4
  have hr := e_460_4
  linear_combination hr

theorem publicBatchWrapper86_f8848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 23) = a (.wire 50 3) * a (.virt 9642) := by
  have c28938 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28939 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28940 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_5
  simp only [← c28938, ← c28939, ← c28940] at e_460_5
  have hr := e_460_5
  linear_combination hr

theorem publicBatchWrapper86_f8849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 27) = a (.wire 50 3) * a (.virt 9643) := by
  have c28941 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28942 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28943 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_6
  simp only [← c28941, ← c28942, ← c28943] at e_460_6
  have hr := e_460_6
  linear_combination hr

theorem publicBatchWrapper86_f8850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 31) = a (.wire 50 3) * a (.virt 9644) := by
  have c28944 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28945 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28946 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_7
  simp only [← c28944, ← c28945, ← c28946] at e_460_7
  have hr := e_460_7
  linear_combination hr

theorem publicBatchWrapper86_f8851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 35) = a (.wire 50 3) * a (.virt 9646) := by
  have c28947 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28948 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28949 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_8
  simp only [← c28947, ← c28948, ← c28949] at e_460_8
  have hr := e_460_8
  linear_combination hr

theorem publicBatchWrapper86_f8852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 39) = a (.wire 50 3) * a (.virt 9647) := by
  have c28950 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28951 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28952 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_9
  simp only [← c28950, ← c28951, ← c28952] at e_460_9
  have hr := e_460_9
  linear_combination hr

theorem publicBatchWrapper86_f8853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 43) = a (.wire 50 3) * a (.virt 9648) := by
  have c28953 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28954 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28955 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_10
  simp only [← c28953, ← c28954, ← c28955] at e_460_10
  have hr := e_460_10
  linear_combination hr

theorem publicBatchWrapper86_f8854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 47) = a (.wire 50 3) * a (.virt 9649) := by
  have c28956 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28957 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28958 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_11
  simp only [← c28956, ← c28957, ← c28958] at e_460_11
  have hr := e_460_11
  linear_combination hr

theorem publicBatchWrapper86_f8855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 51) = a (.wire 50 3) * a (.virt 9651) := by
  have c28959 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28960 := (publicBatchWrapper86_copies905 a h).1
  have c28961 := (publicBatchWrapper86_copies905 a h).2.1
  have e_460_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_12
  simp only [← c28959, ← c28960, ← c28961] at e_460_12
  have hr := e_460_12
  linear_combination hr

theorem publicBatchWrapper86_f8856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 55) = a (.wire 50 3) * a (.virt 9652) := by
  have c28962 := (publicBatchWrapper86_copies905 a h).2.2.1
  have c28963 := (publicBatchWrapper86_copies905 a h).2.2.2.1
  have c28964 := (publicBatchWrapper86_copies905 a h).2.2.2.2.1
  have e_460_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_13
  simp only [← c28962, ← c28963, ← c28964] at e_460_13
  have hr := e_460_13
  linear_combination hr

theorem publicBatchWrapper86_f8857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 59) = a (.wire 50 3) * a (.virt 9653) := by
  have c28965 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.1
  have c28966 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.1
  have c28967 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.1
  have e_460_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_14
  simp only [← c28965, ← c28966, ← c28967] at e_460_14
  have hr := e_460_14
  linear_combination hr

theorem publicBatchWrapper86_f8858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 63) = a (.wire 50 3) * a (.virt 9654) := by
  have c28968 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.1
  have c28969 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.1
  have c28970 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_460_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_15
  simp only [← c28968, ← c28969, ← c28970] at e_460_15
  have hr := e_460_15
  linear_combination hr

theorem publicBatchWrapper86_f8859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 67) = a (.wire 50 3) * a (.virt 9656) := by
  have c28971 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28972 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28973 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_16
  simp only [← c28971, ← c28972, ← c28973] at e_460_16
  have hr := e_460_16
  linear_combination hr

theorem publicBatchWrapper86_f8860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 71) = a (.wire 50 3) * a (.virt 9657) := by
  have c28974 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28975 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28976 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_17
  simp only [← c28974, ← c28975, ← c28976] at e_460_17
  have hr := e_460_17
  linear_combination hr

theorem publicBatchWrapper86_f8861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 75) = a (.wire 50 3) * a (.virt 9658) := by
  have c28977 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28978 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28979 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_18
  simp only [← c28977, ← c28978, ← c28979] at e_460_18
  have hr := e_460_18
  linear_combination hr

theorem publicBatchWrapper86_f8862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 79) = a (.wire 50 3) * a (.virt 9659) := by
  have c28980 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28981 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28982 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_19
  simp only [← c28980, ← c28981, ← c28982] at e_460_19
  have hr := e_460_19
  linear_combination hr

theorem publicBatchWrapper86_f8863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 3) = a (.wire 50 3) * a (.virt 9661) := by
  have c28983 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28984 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28985 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_0
  simp only [← c28983, ← c28984, ← c28985] at e_461_0
  have hr := e_461_0
  linear_combination hr

theorem publicBatchWrapper86_f8864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 7) = a (.wire 50 3) * a (.virt 9662) := by
  have c28986 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28987 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28988 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_1
  simp only [← c28986, ← c28987, ← c28988] at e_461_1
  have hr := e_461_1
  linear_combination hr

theorem publicBatchWrapper86_f8865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 11) = a (.wire 50 3) * a (.virt 9663) := by
  have c28989 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28990 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28991 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_461_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_2
  simp only [← c28989, ← c28990, ← c28991] at e_461_2
  have hr := e_461_2
  linear_combination hr

theorem publicBatchWrapper86_f8866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 15) = a (.wire 50 3) * a (.virt 9664) := by
  have c28992 := (publicBatchWrapper86_copies906 a h).1
  have c28993 := (publicBatchWrapper86_copies906 a h).2.1
  have c28994 := (publicBatchWrapper86_copies906 a h).2.2.1
  have e_461_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_3
  simp only [← c28992, ← c28993, ← c28994] at e_461_3
  have hr := e_461_3
  linear_combination hr

theorem publicBatchWrapper86_f8867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 19) = a (.wire 50 3) * a (.virt 9666) := by
  have c28995 := (publicBatchWrapper86_copies906 a h).2.2.2.1
  have c28996 := (publicBatchWrapper86_copies906 a h).2.2.2.2.1
  have c28997 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.1
  have e_461_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_4
  simp only [← c28995, ← c28996, ← c28997] at e_461_4
  have hr := e_461_4
  linear_combination hr

theorem publicBatchWrapper86_f8868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 23) = a (.wire 50 3) * a (.virt 9667) := by
  have c28998 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.1
  have c28999 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.1
  have c29000 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.1
  have e_461_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_5
  simp only [← c28998, ← c28999, ← c29000] at e_461_5
  have hr := e_461_5
  linear_combination hr

theorem publicBatchWrapper86_f8869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 27) = a (.wire 50 3) * a (.virt 9668) := by
  have c29001 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.1
  have c29002 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29003 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_6
  simp only [← c29001, ← c29002, ← c29003] at e_461_6
  have hr := e_461_6
  linear_combination hr

theorem publicBatchWrapper86_f8870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 31) = a (.wire 50 3) * a (.virt 9669) := by
  have c29004 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29005 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29006 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_7
  simp only [← c29004, ← c29005, ← c29006] at e_461_7
  have hr := e_461_7
  linear_combination hr

theorem publicBatchWrapper86_f8871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 35) = a (.wire 50 3) * a (.virt 9671) := by
  have c29007 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29008 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29009 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_8
  simp only [← c29007, ← c29008, ← c29009] at e_461_8
  have hr := e_461_8
  linear_combination hr

theorem publicBatchWrapper86_f8872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 39) = a (.wire 50 3) * a (.virt 9672) := by
  have c29010 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29011 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29012 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_9
  simp only [← c29010, ← c29011, ← c29012] at e_461_9
  have hr := e_461_9
  linear_combination hr

theorem publicBatchWrapper86_f8873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 43) = a (.wire 50 3) * a (.virt 9673) := by
  have c29013 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29014 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29015 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_10
  simp only [← c29013, ← c29014, ← c29015] at e_461_10
  have hr := e_461_10
  linear_combination hr

theorem publicBatchWrapper86_f8874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 47) = a (.wire 50 3) * a (.virt 9674) := by
  have c29016 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29017 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29018 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_11
  simp only [← c29016, ← c29017, ← c29018] at e_461_11
  have hr := e_461_11
  linear_combination hr

theorem publicBatchWrapper86_f8875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 51) = a (.wire 50 3) * a (.virt 9676) := by
  have c29019 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29020 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29021 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_12
  simp only [← c29019, ← c29020, ← c29021] at e_461_12
  have hr := e_461_12
  linear_combination hr

theorem publicBatchWrapper86_f8876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 55) = a (.wire 50 3) * a (.virt 9677) := by
  have c29022 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29023 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29024 := (publicBatchWrapper86_copies907 a h).1
  have e_461_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_13
  simp only [← c29022, ← c29023, ← c29024] at e_461_13
  have hr := e_461_13
  linear_combination hr

theorem publicBatchWrapper86_f8877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 59) = a (.wire 50 3) * a (.virt 9678) := by
  have c29025 := (publicBatchWrapper86_copies907 a h).2.1
  have c29026 := (publicBatchWrapper86_copies907 a h).2.2.1
  have c29027 := (publicBatchWrapper86_copies907 a h).2.2.2.1
  have e_461_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_14
  simp only [← c29025, ← c29026, ← c29027] at e_461_14
  have hr := e_461_14
  linear_combination hr

theorem publicBatchWrapper86_f8878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 63) = a (.wire 50 3) * a (.virt 9679) := by
  have c29028 := (publicBatchWrapper86_copies907 a h).2.2.2.2.1
  have c29029 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.1
  have c29030 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.1
  have e_461_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_15
  simp only [← c29028, ← c29029, ← c29030] at e_461_15
  have hr := e_461_15
  linear_combination hr

theorem publicBatchWrapper86_f8879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 67) = a (.wire 50 3) * a (.virt 9681) := by
  have c29031 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.1
  have c29032 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.1
  have c29033 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.1
  have e_461_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_16
  simp only [← c29031, ← c29032, ← c29033] at e_461_16
  have hr := e_461_16
  linear_combination hr

theorem publicBatchWrapper86_f8880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 71) = a (.wire 50 3) * a (.virt 9682) := by
  have c29034 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29035 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29036 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_17
  simp only [← c29034, ← c29035, ← c29036] at e_461_17
  have hr := e_461_17
  linear_combination hr

theorem publicBatchWrapper86_f8881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 75) = a (.wire 50 3) * a (.virt 9683) := by
  have c29037 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29038 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29039 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_18
  simp only [← c29037, ← c29038, ← c29039] at e_461_18
  have hr := e_461_18
  linear_combination hr

theorem publicBatchWrapper86_f8882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 79) = a (.wire 50 3) * a (.virt 9684) := by
  have c29040 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29041 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29042 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_19
  simp only [← c29040, ← c29041, ← c29042] at e_461_19
  have hr := e_461_19
  linear_combination hr

theorem publicBatchWrapper86_f8883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 3) = a (.wire 50 3) * a (.virt 9686) := by
  have c29043 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29044 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29045 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_0
  simp only [← c29043, ← c29044, ← c29045] at e_462_0
  have hr := e_462_0
  linear_combination hr

theorem publicBatchWrapper86_f8884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 7) = a (.wire 50 3) * a (.virt 9687) := by
  have c29046 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29047 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29048 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_1
  simp only [← c29046, ← c29047, ← c29048] at e_462_1
  have hr := e_462_1
  linear_combination hr

theorem publicBatchWrapper86_f8885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 11) = a (.wire 50 3) * a (.virt 9688) := by
  have c29049 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29050 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29051 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_2
  simp only [← c29049, ← c29050, ← c29051] at e_462_2
  have hr := e_462_2
  linear_combination hr

theorem publicBatchWrapper86_f8886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 15) = a (.wire 50 3) * a (.virt 9689) := by
  have c29052 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29053 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29054 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_3
  simp only [← c29052, ← c29053, ← c29054] at e_462_3
  have hr := e_462_3
  linear_combination hr

theorem publicBatchWrapper86_f8887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 19) = a (.wire 50 3) * a (.virt 9691) := by
  have c29055 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29056 := (publicBatchWrapper86_copies908 a h).1
  have c29057 := (publicBatchWrapper86_copies908 a h).2.1
  have e_462_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_4
  simp only [← c29055, ← c29056, ← c29057] at e_462_4
  have hr := e_462_4
  linear_combination hr

theorem publicBatchWrapper86_f8888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 23) = a (.wire 50 3) * a (.virt 9692) := by
  have c29058 := (publicBatchWrapper86_copies908 a h).2.2.1
  have c29059 := (publicBatchWrapper86_copies908 a h).2.2.2.1
  have c29060 := (publicBatchWrapper86_copies908 a h).2.2.2.2.1
  have e_462_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_5
  simp only [← c29058, ← c29059, ← c29060] at e_462_5
  have hr := e_462_5
  linear_combination hr

theorem publicBatchWrapper86_f8889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 27) = a (.wire 50 3) * a (.virt 9693) := by
  have c29061 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.1
  have c29062 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.1
  have c29063 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.1
  have e_462_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_6
  simp only [← c29061, ← c29062, ← c29063] at e_462_6
  have hr := e_462_6
  linear_combination hr

theorem publicBatchWrapper86_f8890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 31) = a (.wire 50 3) * a (.virt 9694) := by
  have c29064 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.1
  have c29065 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.1
  have c29066 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_462_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_7
  simp only [← c29064, ← c29065, ← c29066] at e_462_7
  have hr := e_462_7
  linear_combination hr

theorem publicBatchWrapper86_f8891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 35) = a (.wire 50 3) * a (.virt 9696) := by
  have c29067 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29068 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29069 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_8
  simp only [← c29067, ← c29068, ← c29069] at e_462_8
  have hr := e_462_8
  linear_combination hr

theorem publicBatchWrapper86_f8892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 39) = a (.wire 50 3) * a (.virt 9697) := by
  have c29070 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29071 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29072 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_9
  simp only [← c29070, ← c29071, ← c29072] at e_462_9
  have hr := e_462_9
  linear_combination hr

theorem publicBatchWrapper86_f8893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 43) = a (.wire 50 3) * a (.virt 9698) := by
  have c29073 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29074 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29075 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_10
  simp only [← c29073, ← c29074, ← c29075] at e_462_10
  have hr := e_462_10
  linear_combination hr

theorem publicBatchWrapper86_f8894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 47) = a (.wire 50 3) * a (.virt 9699) := by
  have c29076 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29077 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29078 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_11
  simp only [← c29076, ← c29077, ← c29078] at e_462_11
  have hr := e_462_11
  linear_combination hr

theorem publicBatchWrapper86_f8895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 51) = a (.wire 50 3) * a (.virt 9701) := by
  have c29079 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29080 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29081 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_12
  simp only [← c29079, ← c29080, ← c29081] at e_462_12
  have hr := e_462_12
  linear_combination hr

theorem publicBatchWrapper86_f8896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 55) = a (.wire 50 3) * a (.virt 9702) := by
  have c29082 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29083 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29084 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_13
  simp only [← c29082, ← c29083, ← c29084] at e_462_13
  have hr := e_462_13
  linear_combination hr

theorem publicBatchWrapper86_f8897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 59) = a (.wire 50 3) * a (.virt 9703) := by
  have c29085 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29086 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29087 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_462_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_14
  simp only [← c29085, ← c29086, ← c29087] at e_462_14
  have hr := e_462_14
  linear_combination hr

theorem publicBatchWrapper86_f8898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 63) = a (.wire 50 3) * a (.virt 9704) := by
  have c29088 := (publicBatchWrapper86_copies909 a h).1
  have c29089 := (publicBatchWrapper86_copies909 a h).2.1
  have c29090 := (publicBatchWrapper86_copies909 a h).2.2.1
  have e_462_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_15
  simp only [← c29088, ← c29089, ← c29090] at e_462_15
  have hr := e_462_15
  linear_combination hr

theorem publicBatchWrapper86_f8899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 67) = a (.wire 50 3) * a (.virt 9706) := by
  have c29091 := (publicBatchWrapper86_copies909 a h).2.2.2.1
  have c29092 := (publicBatchWrapper86_copies909 a h).2.2.2.2.1
  have c29093 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.1
  have e_462_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_16
  simp only [← c29091, ← c29092, ← c29093] at e_462_16
  have hr := e_462_16
  linear_combination hr

theorem publicBatchWrapper86_f8900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 71) = a (.wire 50 3) * a (.virt 9707) := by
  have c29094 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.1
  have c29095 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.1
  have c29096 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.1
  have e_462_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_17
  simp only [← c29094, ← c29095, ← c29096] at e_462_17
  have hr := e_462_17
  linear_combination hr

theorem publicBatchWrapper86_f8901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 75) = a (.wire 50 3) * a (.virt 9708) := by
  have c29097 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.1
  have c29098 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29099 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_18
  simp only [← c29097, ← c29098, ← c29099] at e_462_18
  have hr := e_462_18
  linear_combination hr

theorem publicBatchWrapper86_f8902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 79) = a (.wire 50 3) * a (.virt 9709) := by
  have c29100 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29101 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29102 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_19
  simp only [← c29100, ← c29101, ← c29102] at e_462_19
  have hr := e_462_19
  linear_combination hr

theorem publicBatchWrapper86_f8903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 3) = a (.wire 50 3) * a (.virt 9711) := by
  have c29103 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29104 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29105 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_0
  simp only [← c29103, ← c29104, ← c29105] at e_463_0
  have hr := e_463_0
  linear_combination hr

theorem publicBatchWrapper86_f8904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 7) = a (.wire 50 3) * a (.virt 9712) := by
  have c29106 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29107 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29108 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_1
  simp only [← c29106, ← c29107, ← c29108] at e_463_1
  have hr := e_463_1
  linear_combination hr

theorem publicBatchWrapper86_f8905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 11) = a (.wire 50 3) * a (.virt 9713) := by
  have c29109 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29110 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29111 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_2
  simp only [← c29109, ← c29110, ← c29111] at e_463_2
  have hr := e_463_2
  linear_combination hr

theorem publicBatchWrapper86_f8906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 15) = a (.wire 50 3) * a (.virt 9714) := by
  have c29112 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29113 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29114 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_3
  simp only [← c29112, ← c29113, ← c29114] at e_463_3
  have hr := e_463_3
  linear_combination hr

theorem publicBatchWrapper86_f8907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 19) = a (.wire 50 3) * a (.virt 9716) := by
  have c29115 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29116 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29117 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_4
  simp only [← c29115, ← c29116, ← c29117] at e_463_4
  have hr := e_463_4
  linear_combination hr

theorem publicBatchWrapper86_f8908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 23) = a (.wire 50 3) * a (.virt 9717) := by
  have c29118 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29119 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29120 := (publicBatchWrapper86_copies910 a h).1
  have e_463_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_5
  simp only [← c29118, ← c29119, ← c29120] at e_463_5
  have hr := e_463_5
  linear_combination hr

theorem publicBatchWrapper86_f8909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 27) = a (.wire 50 3) * a (.virt 9718) := by
  have c29121 := (publicBatchWrapper86_copies910 a h).2.1
  have c29122 := (publicBatchWrapper86_copies910 a h).2.2.1
  have c29123 := (publicBatchWrapper86_copies910 a h).2.2.2.1
  have e_463_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_6
  simp only [← c29121, ← c29122, ← c29123] at e_463_6
  have hr := e_463_6
  linear_combination hr

theorem publicBatchWrapper86_f8910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 31) = a (.wire 50 3) * a (.virt 9719) := by
  have c29124 := (publicBatchWrapper86_copies910 a h).2.2.2.2.1
  have c29125 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.1
  have c29126 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.1
  have e_463_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_7
  simp only [← c29124, ← c29125, ← c29126] at e_463_7
  have hr := e_463_7
  linear_combination hr

theorem publicBatchWrapper86_f8911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 35) = a (.wire 50 3) * a (.virt 9721) := by
  have c29127 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.1
  have c29128 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.1
  have c29129 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.1
  have e_463_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_8
  simp only [← c29127, ← c29128, ← c29129] at e_463_8
  have hr := e_463_8
  linear_combination hr

theorem publicBatchWrapper86_f8912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 39) = a (.wire 50 3) * a (.virt 9722) := by
  have c29130 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29131 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29132 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_9
  simp only [← c29130, ← c29131, ← c29132] at e_463_9
  have hr := e_463_9
  linear_combination hr

theorem publicBatchWrapper86_f8913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 43) = a (.wire 50 3) * a (.virt 9723) := by
  have c29133 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29134 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29135 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_10
  simp only [← c29133, ← c29134, ← c29135] at e_463_10
  have hr := e_463_10
  linear_combination hr

theorem publicBatchWrapper86_f8914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 47) = a (.wire 50 3) * a (.virt 9724) := by
  have c29136 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29137 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29138 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_11
  simp only [← c29136, ← c29137, ← c29138] at e_463_11
  have hr := e_463_11
  linear_combination hr

theorem publicBatchWrapper86_f8915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 51) = a (.wire 50 3) * a (.virt 9726) := by
  have c29139 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29140 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29141 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_12
  simp only [← c29139, ← c29140, ← c29141] at e_463_12
  have hr := e_463_12
  linear_combination hr

theorem publicBatchWrapper86_f8916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 55) = a (.wire 50 3) * a (.virt 9727) := by
  have c29142 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29143 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29144 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_13
  simp only [← c29142, ← c29143, ← c29144] at e_463_13
  have hr := e_463_13
  linear_combination hr

theorem publicBatchWrapper86_f8917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 59) = a (.wire 50 3) * a (.virt 9728) := by
  have c29145 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29146 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29147 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_14
  simp only [← c29145, ← c29146, ← c29147] at e_463_14
  have hr := e_463_14
  linear_combination hr

theorem publicBatchWrapper86_f8918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 63) = a (.wire 50 3) * a (.virt 9729) := by
  have c29148 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29149 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29150 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_15
  simp only [← c29148, ← c29149, ← c29150] at e_463_15
  have hr := e_463_15
  linear_combination hr

theorem publicBatchWrapper86_f8919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 67) = a (.wire 50 3) * a (.virt 9731) := by
  have c29151 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29152 := (publicBatchWrapper86_copies911 a h).1
  have c29153 := (publicBatchWrapper86_copies911 a h).2.1
  have e_463_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_16
  simp only [← c29151, ← c29152, ← c29153] at e_463_16
  have hr := e_463_16
  linear_combination hr

theorem publicBatchWrapper86_f8920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 71) = a (.wire 50 3) * a (.virt 9732) := by
  have c29154 := (publicBatchWrapper86_copies911 a h).2.2.1
  have c29155 := (publicBatchWrapper86_copies911 a h).2.2.2.1
  have c29156 := (publicBatchWrapper86_copies911 a h).2.2.2.2.1
  have e_463_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_17
  simp only [← c29154, ← c29155, ← c29156] at e_463_17
  have hr := e_463_17
  linear_combination hr

theorem publicBatchWrapper86_f8921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 75) = a (.wire 50 3) * a (.virt 9733) := by
  have c29157 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.1
  have c29158 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.1
  have c29159 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.1
  have e_463_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_18
  simp only [← c29157, ← c29158, ← c29159] at e_463_18
  have hr := e_463_18
  linear_combination hr

theorem publicBatchWrapper86_f8922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 79) = a (.wire 50 3) * a (.virt 9734) := by
  have c29160 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.1
  have c29161 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.1
  have c29162 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_463_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_19
  simp only [← c29160, ← c29161, ← c29162] at e_463_19
  have hr := e_463_19
  linear_combination hr

theorem publicBatchWrapper86_f8923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 3) = a (.wire 50 3) * a (.virt 9736) := by
  have c29163 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29164 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29165 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_0
  simp only [← c29163, ← c29164, ← c29165] at e_464_0
  have hr := e_464_0
  linear_combination hr

theorem publicBatchWrapper86_f8924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 7) = a (.wire 50 3) * a (.virt 9737) := by
  have c29166 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29167 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29168 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_1
  simp only [← c29166, ← c29167, ← c29168] at e_464_1
  have hr := e_464_1
  linear_combination hr

theorem publicBatchWrapper86_f8925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 11) = a (.wire 50 3) * a (.virt 9738) := by
  have c29169 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29170 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29171 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_2
  simp only [← c29169, ← c29170, ← c29171] at e_464_2
  have hr := e_464_2
  linear_combination hr

theorem publicBatchWrapper86_f8926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 15) = a (.wire 50 3) * a (.virt 9739) := by
  have c29172 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29173 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29174 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_3
  simp only [← c29172, ← c29173, ← c29174] at e_464_3
  have hr := e_464_3
  linear_combination hr

theorem publicBatchWrapper86_f8927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 19) = a (.wire 50 3) * a (.virt 9741) := by
  have c29175 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29176 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29177 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_4
  simp only [← c29175, ← c29176, ← c29177] at e_464_4
  have hr := e_464_4
  linear_combination hr

theorem publicBatchWrapper86_f8928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 23) = a (.wire 50 3) * a (.virt 9742) := by
  have c29178 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29179 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29180 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_5
  simp only [← c29178, ← c29179, ← c29180] at e_464_5
  have hr := e_464_5
  linear_combination hr

theorem publicBatchWrapper86_f8929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 27) = a (.wire 50 3) * a (.virt 9743) := by
  have c29181 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29182 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29183 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_464_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_6
  simp only [← c29181, ← c29182, ← c29183] at e_464_6
  have hr := e_464_6
  linear_combination hr

theorem publicBatchWrapper86_f8930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 31) = a (.wire 50 3) * a (.virt 9744) := by
  have c29184 := (publicBatchWrapper86_copies912 a h).1
  have c29185 := (publicBatchWrapper86_copies912 a h).2.1
  have c29186 := (publicBatchWrapper86_copies912 a h).2.2.1
  have e_464_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_7
  simp only [← c29184, ← c29185, ← c29186] at e_464_7
  have hr := e_464_7
  linear_combination hr

theorem publicBatchWrapper86_f8931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 35) = a (.wire 50 3) * a (.virt 9746) := by
  have c29187 := (publicBatchWrapper86_copies912 a h).2.2.2.1
  have c29188 := (publicBatchWrapper86_copies912 a h).2.2.2.2.1
  have c29189 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.1
  have e_464_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_8
  simp only [← c29187, ← c29188, ← c29189] at e_464_8
  have hr := e_464_8
  linear_combination hr

theorem publicBatchWrapper86_f8932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 39) = a (.wire 50 3) * a (.virt 9747) := by
  have c29190 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.1
  have c29191 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.1
  have c29192 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.1
  have e_464_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_9
  simp only [← c29190, ← c29191, ← c29192] at e_464_9
  have hr := e_464_9
  linear_combination hr

theorem publicBatchWrapper86_f8933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 43) = a (.wire 50 3) * a (.virt 9748) := by
  have c29193 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.1
  have c29194 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29195 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_10
  simp only [← c29193, ← c29194, ← c29195] at e_464_10
  have hr := e_464_10
  linear_combination hr

theorem publicBatchWrapper86_f8934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 47) = a (.wire 50 3) * a (.virt 9749) := by
  have c29196 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29197 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29198 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_11
  simp only [← c29196, ← c29197, ← c29198] at e_464_11
  have hr := e_464_11
  linear_combination hr

theorem publicBatchWrapper86_f8935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 51) = a (.wire 50 3) * a (.virt 9751) := by
  have c29199 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29200 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29201 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_12
  simp only [← c29199, ← c29200, ← c29201] at e_464_12
  have hr := e_464_12
  linear_combination hr

theorem publicBatchWrapper86_f8936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 55) = a (.wire 50 3) * a (.virt 9752) := by
  have c29202 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29203 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29204 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_13
  simp only [← c29202, ← c29203, ← c29204] at e_464_13
  have hr := e_464_13
  linear_combination hr

theorem publicBatchWrapper86_f8937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 59) = a (.wire 50 3) * a (.virt 9753) := by
  have c29205 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29206 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29207 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_14
  simp only [← c29205, ← c29206, ← c29207] at e_464_14
  have hr := e_464_14
  linear_combination hr

theorem publicBatchWrapper86_f8938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 63) = a (.wire 50 3) * a (.virt 9754) := by
  have c29208 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29209 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29210 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_15
  simp only [← c29208, ← c29209, ← c29210] at e_464_15
  have hr := e_464_15
  linear_combination hr

theorem publicBatchWrapper86_f8939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 67) = a (.wire 50 3) * a (.virt 9756) := by
  have c29211 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29212 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29213 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_16
  simp only [← c29211, ← c29212, ← c29213] at e_464_16
  have hr := e_464_16
  linear_combination hr

theorem publicBatchWrapper86_f8940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 71) = a (.wire 50 3) * a (.virt 9757) := by
  have c29214 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29215 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29216 := (publicBatchWrapper86_copies913 a h).1
  have e_464_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_17
  simp only [← c29214, ← c29215, ← c29216] at e_464_17
  have hr := e_464_17
  linear_combination hr

theorem publicBatchWrapper86_f8941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 75) = a (.wire 50 3) * a (.virt 9758) := by
  have c29217 := (publicBatchWrapper86_copies913 a h).2.1
  have c29218 := (publicBatchWrapper86_copies913 a h).2.2.1
  have c29219 := (publicBatchWrapper86_copies913 a h).2.2.2.1
  have e_464_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_18
  simp only [← c29217, ← c29218, ← c29219] at e_464_18
  have hr := e_464_18
  linear_combination hr

theorem publicBatchWrapper86_f8942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 79) = a (.wire 50 3) * a (.virt 9759) := by
  have c29220 := (publicBatchWrapper86_copies913 a h).2.2.2.2.1
  have c29221 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.1
  have c29222 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.1
  have e_464_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_19
  simp only [← c29220, ← c29221, ← c29222] at e_464_19
  have hr := e_464_19
  linear_combination hr

theorem publicBatchWrapper86_f8943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 3) = a (.wire 50 3) * a (.virt 9761) := by
  have c29223 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.1
  have c29224 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.1
  have c29225 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.1
  have e_465_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_0
  simp only [← c29223, ← c29224, ← c29225] at e_465_0
  have hr := e_465_0
  linear_combination hr

theorem publicBatchWrapper86_f8944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 7) = a (.wire 50 3) * a (.virt 9762) := by
  have c29226 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29227 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29228 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_1
  simp only [← c29226, ← c29227, ← c29228] at e_465_1
  have hr := e_465_1
  linear_combination hr

theorem publicBatchWrapper86_f8945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 11) = a (.wire 50 3) * a (.virt 9763) := by
  have c29229 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29230 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29231 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_2
  simp only [← c29229, ← c29230, ← c29231] at e_465_2
  have hr := e_465_2
  linear_combination hr

theorem publicBatchWrapper86_f8946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 15) = a (.wire 50 3) * a (.virt 9764) := by
  have c29232 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29233 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29234 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_3
  simp only [← c29232, ← c29233, ← c29234] at e_465_3
  have hr := e_465_3
  linear_combination hr

theorem publicBatchWrapper86_f8947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 19) = a (.wire 50 3) * a (.virt 9766) := by
  have c29235 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29236 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29237 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_4
  simp only [← c29235, ← c29236, ← c29237] at e_465_4
  have hr := e_465_4
  linear_combination hr

theorem publicBatchWrapper86_f8948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 23) = a (.wire 50 3) * a (.virt 9767) := by
  have c29238 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29239 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29240 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_5
  simp only [← c29238, ← c29239, ← c29240] at e_465_5
  have hr := e_465_5
  linear_combination hr

theorem publicBatchWrapper86_f8949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 27) = a (.wire 50 3) * a (.virt 9768) := by
  have c29241 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29242 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29243 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_6
  simp only [← c29241, ← c29242, ← c29243] at e_465_6
  have hr := e_465_6
  linear_combination hr

theorem publicBatchWrapper86_f8950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 31) = a (.wire 50 3) * a (.virt 9769) := by
  have c29244 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29245 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29246 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_7
  simp only [← c29244, ← c29245, ← c29246] at e_465_7
  have hr := e_465_7
  linear_combination hr

theorem publicBatchWrapper86_f8951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 35) = a (.wire 50 39) * a (.virt 9811) := by
  have c29247 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29248 := (publicBatchWrapper86_copies914 a h).1
  have c29249 := (publicBatchWrapper86_copies914 a h).2.1
  have e_465_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_8
  simp only [← c29247, ← c29248, ← c29249] at e_465_8
  have hr := e_465_8
  linear_combination hr

theorem publicBatchWrapper86_f8952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 39) = a (.wire 50 39) * a (.virt 9812) := by
  have c29250 := (publicBatchWrapper86_copies914 a h).2.2.1
  have c29251 := (publicBatchWrapper86_copies914 a h).2.2.2.1
  have c29252 := (publicBatchWrapper86_copies914 a h).2.2.2.2.1
  have e_465_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_9
  simp only [← c29250, ← c29251, ← c29252] at e_465_9
  have hr := e_465_9
  linear_combination hr

theorem publicBatchWrapper86_f8953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 43) = a (.wire 50 39) * a (.virt 9813) := by
  have c29253 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.1
  have c29254 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.1
  have c29255 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.1
  have e_465_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_10
  simp only [← c29253, ← c29254, ← c29255] at e_465_10
  have hr := e_465_10
  linear_combination hr

theorem publicBatchWrapper86_f8954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 47) = a (.wire 50 39) * a (.virt 9814) := by
  have c29256 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.1
  have c29257 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.1
  have c29258 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_465_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_11
  simp only [← c29256, ← c29257, ← c29258] at e_465_11
  have hr := e_465_11
  linear_combination hr

theorem publicBatchWrapper86_f8955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 51) = a (.wire 50 39) * a (.virt 9816) := by
  have c29259 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29260 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29261 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_12
  simp only [← c29259, ← c29260, ← c29261] at e_465_12
  have hr := e_465_12
  linear_combination hr

theorem publicBatchWrapper86_f8956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 55) = a (.wire 50 39) * a (.virt 9817) := by
  have c29262 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29263 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29264 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_13
  simp only [← c29262, ← c29263, ← c29264] at e_465_13
  have hr := e_465_13
  linear_combination hr

theorem publicBatchWrapper86_f8957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 59) = a (.wire 50 39) * a (.virt 9818) := by
  have c29265 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29266 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29267 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_14
  simp only [← c29265, ← c29266, ← c29267] at e_465_14
  have hr := e_465_14
  linear_combination hr

theorem publicBatchWrapper86_f8958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 63) = a (.wire 50 39) * a (.virt 9819) := by
  have c29268 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29269 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29270 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_15
  simp only [← c29268, ← c29269, ← c29270] at e_465_15
  have hr := e_465_15
  linear_combination hr

theorem publicBatchWrapper86_f8959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 67) = a (.wire 50 39) * a (.virt 9821) := by
  have c29271 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29272 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29273 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_16
  simp only [← c29271, ← c29272, ← c29273] at e_465_16
  have hr := e_465_16
  linear_combination hr

theorem publicBatchWrapper86_f8960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 71) = a (.wire 50 39) * a (.virt 9822) := by
  have c29274 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29275 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29276 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_17
  simp only [← c29274, ← c29275, ← c29276] at e_465_17
  have hr := e_465_17
  linear_combination hr

theorem publicBatchWrapper86_f8961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 75) = a (.wire 50 39) * a (.virt 9823) := by
  have c29277 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29278 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29279 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_465_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_18
  simp only [← c29277, ← c29278, ← c29279] at e_465_18
  have hr := e_465_18
  linear_combination hr

theorem publicBatchWrapper86_f8962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 79) = a (.wire 50 39) * a (.virt 9824) := by
  have c29280 := (publicBatchWrapper86_copies915 a h).1
  have c29281 := (publicBatchWrapper86_copies915 a h).2.1
  have c29282 := (publicBatchWrapper86_copies915 a h).2.2.1
  have e_465_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_19
  simp only [← c29280, ← c29281, ← c29282] at e_465_19
  have hr := e_465_19
  linear_combination hr

theorem publicBatchWrapper86_f8963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 3) = a (.wire 50 39) * a (.virt 9826) := by
  have c29283 := (publicBatchWrapper86_copies915 a h).2.2.2.1
  have c29284 := (publicBatchWrapper86_copies915 a h).2.2.2.2.1
  have c29285 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.1
  have e_466_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_0
  simp only [← c29283, ← c29284, ← c29285] at e_466_0
  have hr := e_466_0
  linear_combination hr

theorem publicBatchWrapper86_f8964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 7) = a (.wire 50 39) * a (.virt 9827) := by
  have c29286 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.1
  have c29287 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.1
  have c29288 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.1
  have e_466_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_1
  simp only [← c29286, ← c29287, ← c29288] at e_466_1
  have hr := e_466_1
  linear_combination hr

theorem publicBatchWrapper86_f8965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 11) = a (.wire 50 39) * a (.virt 9828) := by
  have c29289 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.1
  have c29290 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29291 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_2
  simp only [← c29289, ← c29290, ← c29291] at e_466_2
  have hr := e_466_2
  linear_combination hr

theorem publicBatchWrapper86_f8966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 15) = a (.wire 50 39) * a (.virt 9829) := by
  have c29292 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29293 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29294 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_3
  simp only [← c29292, ← c29293, ← c29294] at e_466_3
  have hr := e_466_3
  linear_combination hr

theorem publicBatchWrapper86_f8967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 19) = a (.wire 50 39) * a (.virt 9831) := by
  have c29295 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29296 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29297 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_4
  simp only [← c29295, ← c29296, ← c29297] at e_466_4
  have hr := e_466_4
  linear_combination hr

theorem publicBatchWrapper86_f8968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 23) = a (.wire 50 39) * a (.virt 9832) := by
  have c29298 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29299 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29300 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_5
  simp only [← c29298, ← c29299, ← c29300] at e_466_5
  have hr := e_466_5
  linear_combination hr

theorem publicBatchWrapper86_f8969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 27) = a (.wire 50 39) * a (.virt 9833) := by
  have c29301 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29302 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29303 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_6
  simp only [← c29301, ← c29302, ← c29303] at e_466_6
  have hr := e_466_6
  linear_combination hr

theorem publicBatchWrapper86_f8970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 31) = a (.wire 50 39) * a (.virt 9834) := by
  have c29304 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29305 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29306 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_7
  simp only [← c29304, ← c29305, ← c29306] at e_466_7
  have hr := e_466_7
  linear_combination hr

theorem publicBatchWrapper86_f8971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 35) = a (.wire 50 39) * a (.virt 9836) := by
  have c29307 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29308 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29309 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_8
  simp only [← c29307, ← c29308, ← c29309] at e_466_8
  have hr := e_466_8
  linear_combination hr

theorem publicBatchWrapper86_f8972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 39) = a (.wire 50 39) * a (.virt 9837) := by
  have c29310 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29311 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29312 := (publicBatchWrapper86_copies916 a h).1
  have e_466_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_9
  simp only [← c29310, ← c29311, ← c29312] at e_466_9
  have hr := e_466_9
  linear_combination hr

theorem publicBatchWrapper86_f8973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 43) = a (.wire 50 39) * a (.virt 9838) := by
  have c29313 := (publicBatchWrapper86_copies916 a h).2.1
  have c29314 := (publicBatchWrapper86_copies916 a h).2.2.1
  have c29315 := (publicBatchWrapper86_copies916 a h).2.2.2.1
  have e_466_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_10
  simp only [← c29313, ← c29314, ← c29315] at e_466_10
  have hr := e_466_10
  linear_combination hr

theorem publicBatchWrapper86_f8974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 47) = a (.wire 50 39) * a (.virt 9839) := by
  have c29316 := (publicBatchWrapper86_copies916 a h).2.2.2.2.1
  have c29317 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.1
  have c29318 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.1
  have e_466_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_11
  simp only [← c29316, ← c29317, ← c29318] at e_466_11
  have hr := e_466_11
  linear_combination hr

theorem publicBatchWrapper86_f8975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 51) = a (.wire 50 39) * a (.virt 9841) := by
  have c29319 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.1
  have c29320 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.1
  have c29321 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.1
  have e_466_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_12
  simp only [← c29319, ← c29320, ← c29321] at e_466_12
  have hr := e_466_12
  linear_combination hr

theorem publicBatchWrapper86_f8976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 55) = a (.wire 50 39) * a (.virt 9842) := by
  have c29322 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29323 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29324 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_13
  simp only [← c29322, ← c29323, ← c29324] at e_466_13
  have hr := e_466_13
  linear_combination hr

theorem publicBatchWrapper86_f8977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 59) = a (.wire 50 39) * a (.virt 9843) := by
  have c29325 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29326 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29327 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_14
  simp only [← c29325, ← c29326, ← c29327] at e_466_14
  have hr := e_466_14
  linear_combination hr

theorem publicBatchWrapper86_f8978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 63) = a (.wire 50 39) * a (.virt 9844) := by
  have c29328 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29329 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29330 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_15
  simp only [← c29328, ← c29329, ← c29330] at e_466_15
  have hr := e_466_15
  linear_combination hr

theorem publicBatchWrapper86_f8979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 67) = a (.wire 50 39) * a (.virt 9846) := by
  have c29331 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29332 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29333 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_16
  simp only [← c29331, ← c29332, ← c29333] at e_466_16
  have hr := e_466_16
  linear_combination hr

theorem publicBatchWrapper86_f8980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 71) = a (.wire 50 39) * a (.virt 9847) := by
  have c29334 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29335 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29336 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_17
  simp only [← c29334, ← c29335, ← c29336] at e_466_17
  have hr := e_466_17
  linear_combination hr

theorem publicBatchWrapper86_f8981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 75) = a (.wire 50 39) * a (.virt 9848) := by
  have c29337 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29338 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29339 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_18
  simp only [← c29337, ← c29338, ← c29339] at e_466_18
  have hr := e_466_18
  linear_combination hr

theorem publicBatchWrapper86_f8982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 79) = a (.wire 50 39) * a (.virt 9849) := by
  have c29340 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29341 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29342 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_19
  simp only [← c29340, ← c29341, ← c29342] at e_466_19
  have hr := e_466_19
  linear_combination hr

theorem publicBatchWrapper86_f8983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 3) = a (.wire 50 39) * a (.virt 9851) := by
  have c29343 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29344 := (publicBatchWrapper86_copies917 a h).1
  have c29345 := (publicBatchWrapper86_copies917 a h).2.1
  have e_467_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_0
  simp only [← c29343, ← c29344, ← c29345] at e_467_0
  have hr := e_467_0
  linear_combination hr

theorem publicBatchWrapper86_f8984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 7) = a (.wire 50 39) * a (.virt 9852) := by
  have c29346 := (publicBatchWrapper86_copies917 a h).2.2.1
  have c29347 := (publicBatchWrapper86_copies917 a h).2.2.2.1
  have c29348 := (publicBatchWrapper86_copies917 a h).2.2.2.2.1
  have e_467_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_1
  simp only [← c29346, ← c29347, ← c29348] at e_467_1
  have hr := e_467_1
  linear_combination hr

theorem publicBatchWrapper86_f8985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 11) = a (.wire 50 39) * a (.virt 9853) := by
  have c29349 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.1
  have c29350 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.1
  have c29351 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.1
  have e_467_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_2
  simp only [← c29349, ← c29350, ← c29351] at e_467_2
  have hr := e_467_2
  linear_combination hr

theorem publicBatchWrapper86_f8986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 15) = a (.wire 50 39) * a (.virt 9854) := by
  have c29352 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.1
  have c29353 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.1
  have c29354 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_467_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_3
  simp only [← c29352, ← c29353, ← c29354] at e_467_3
  have hr := e_467_3
  linear_combination hr

theorem publicBatchWrapper86_f8987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 19) = a (.wire 50 39) * a (.virt 9856) := by
  have c29355 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29356 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29357 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_4
  simp only [← c29355, ← c29356, ← c29357] at e_467_4
  have hr := e_467_4
  linear_combination hr

theorem publicBatchWrapper86_f8988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 23) = a (.wire 50 39) * a (.virt 9857) := by
  have c29358 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29359 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29360 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_5
  simp only [← c29358, ← c29359, ← c29360] at e_467_5
  have hr := e_467_5
  linear_combination hr

theorem publicBatchWrapper86_f8989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 27) = a (.wire 50 39) * a (.virt 9858) := by
  have c29361 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29362 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29363 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_6
  simp only [← c29361, ← c29362, ← c29363] at e_467_6
  have hr := e_467_6
  linear_combination hr

theorem publicBatchWrapper86_f8990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 31) = a (.wire 50 39) * a (.virt 9859) := by
  have c29364 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29365 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29366 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_7
  simp only [← c29364, ← c29365, ← c29366] at e_467_7
  have hr := e_467_7
  linear_combination hr

theorem publicBatchWrapper86_f8991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 35) = a (.wire 50 39) * a (.virt 9861) := by
  have c29367 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29368 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29369 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_8
  simp only [← c29367, ← c29368, ← c29369] at e_467_8
  have hr := e_467_8
  linear_combination hr

theorem publicBatchWrapper86_f8992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 39) = a (.wire 50 39) * a (.virt 9862) := by
  have c29370 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29371 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29372 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_9
  simp only [← c29370, ← c29371, ← c29372] at e_467_9
  have hr := e_467_9
  linear_combination hr

theorem publicBatchWrapper86_f8993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 43) = a (.wire 50 39) * a (.virt 9863) := by
  have c29373 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29374 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29375 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_467_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_10
  simp only [← c29373, ← c29374, ← c29375] at e_467_10
  have hr := e_467_10
  linear_combination hr

theorem publicBatchWrapper86_f8994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 47) = a (.wire 50 39) * a (.virt 9864) := by
  have c29376 := (publicBatchWrapper86_copies918 a h).1
  have c29377 := (publicBatchWrapper86_copies918 a h).2.1
  have c29378 := (publicBatchWrapper86_copies918 a h).2.2.1
  have e_467_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_11
  simp only [← c29376, ← c29377, ← c29378] at e_467_11
  have hr := e_467_11
  linear_combination hr

theorem publicBatchWrapper86_f8995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 51) = a (.wire 50 39) * a (.virt 9866) := by
  have c29379 := (publicBatchWrapper86_copies918 a h).2.2.2.1
  have c29380 := (publicBatchWrapper86_copies918 a h).2.2.2.2.1
  have c29381 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.1
  have e_467_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_12
  simp only [← c29379, ← c29380, ← c29381] at e_467_12
  have hr := e_467_12
  linear_combination hr

theorem publicBatchWrapper86_f8996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 55) = a (.wire 50 39) * a (.virt 9867) := by
  have c29382 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.1
  have c29383 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.1
  have c29384 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.1
  have e_467_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_13
  simp only [← c29382, ← c29383, ← c29384] at e_467_13
  have hr := e_467_13
  linear_combination hr

theorem publicBatchWrapper86_f8997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 59) = a (.wire 50 39) * a (.virt 9868) := by
  have c29385 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.1
  have c29386 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29387 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_14
  simp only [← c29385, ← c29386, ← c29387] at e_467_14
  have hr := e_467_14
  linear_combination hr

theorem publicBatchWrapper86_f8998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 63) = a (.wire 50 39) * a (.virt 9869) := by
  have c29388 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29389 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29390 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_15
  simp only [← c29388, ← c29389, ← c29390] at e_467_15
  have hr := e_467_15
  linear_combination hr

theorem publicBatchWrapper86_f8999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 67) = a (.wire 50 39) * a (.virt 9871) := by
  have c29391 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29392 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29393 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_16
  simp only [← c29391, ← c29392, ← c29393] at e_467_16
  have hr := e_467_16
  linear_combination hr

theorem publicBatchWrapper86_f9000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 71) = a (.wire 50 39) * a (.virt 9872) := by
  have c29394 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29395 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29396 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_17
  simp only [← c29394, ← c29395, ← c29396] at e_467_17
  have hr := e_467_17
  linear_combination hr

theorem publicBatchWrapper86_f9001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 75) = a (.wire 50 39) * a (.virt 9873) := by
  have c29397 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29398 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29399 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_18
  simp only [← c29397, ← c29398, ← c29399] at e_467_18
  have hr := e_467_18
  linear_combination hr

theorem publicBatchWrapper86_f9002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 79) = a (.wire 50 39) * a (.virt 9874) := by
  have c29400 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29401 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29402 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_19
  simp only [← c29400, ← c29401, ← c29402] at e_467_19
  have hr := e_467_19
  linear_combination hr

theorem publicBatchWrapper86_f9003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 3) = a (.wire 50 39) * a (.virt 9876) := by
  have c29403 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29404 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29405 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_0
  simp only [← c29403, ← c29404, ← c29405] at e_468_0
  have hr := e_468_0
  linear_combination hr

theorem publicBatchWrapper86_f9004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 7) = a (.wire 50 39) * a (.virt 9877) := by
  have c29406 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29407 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29408 := (publicBatchWrapper86_copies919 a h).1
  have e_468_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_1
  simp only [← c29406, ← c29407, ← c29408] at e_468_1
  have hr := e_468_1
  linear_combination hr

theorem publicBatchWrapper86_f9005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 11) = a (.wire 50 39) * a (.virt 9878) := by
  have c29409 := (publicBatchWrapper86_copies919 a h).2.1
  have c29410 := (publicBatchWrapper86_copies919 a h).2.2.1
  have c29411 := (publicBatchWrapper86_copies919 a h).2.2.2.1
  have e_468_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_2
  simp only [← c29409, ← c29410, ← c29411] at e_468_2
  have hr := e_468_2
  linear_combination hr

theorem publicBatchWrapper86_f9006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 15) = a (.wire 50 39) * a (.virt 9879) := by
  have c29412 := (publicBatchWrapper86_copies919 a h).2.2.2.2.1
  have c29413 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.1
  have c29414 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.1
  have e_468_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_3
  simp only [← c29412, ← c29413, ← c29414] at e_468_3
  have hr := e_468_3
  linear_combination hr

theorem publicBatchWrapper86_f9007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 19) = a (.wire 50 39) * a (.virt 9881) := by
  have c29415 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.1
  have c29416 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.1
  have c29417 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.1
  have e_468_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_4
  simp only [← c29415, ← c29416, ← c29417] at e_468_4
  have hr := e_468_4
  linear_combination hr

theorem publicBatchWrapper86_f9008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 23) = a (.wire 50 39) * a (.virt 9882) := by
  have c29418 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29419 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29420 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_5
  simp only [← c29418, ← c29419, ← c29420] at e_468_5
  have hr := e_468_5
  linear_combination hr

theorem publicBatchWrapper86_f9009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 27) = a (.wire 50 39) * a (.virt 9883) := by
  have c29421 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29422 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29423 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_6
  simp only [← c29421, ← c29422, ← c29423] at e_468_6
  have hr := e_468_6
  linear_combination hr

theorem publicBatchWrapper86_f9010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 31) = a (.wire 50 39) * a (.virt 9884) := by
  have c29424 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29425 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29426 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_7
  simp only [← c29424, ← c29425, ← c29426] at e_468_7
  have hr := e_468_7
  linear_combination hr

theorem publicBatchWrapper86_f9011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 35) = a (.wire 50 39) * a (.virt 9886) := by
  have c29427 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29428 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29429 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_8
  simp only [← c29427, ← c29428, ← c29429] at e_468_8
  have hr := e_468_8
  linear_combination hr

theorem publicBatchWrapper86_f9012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 39) = a (.wire 50 39) * a (.virt 9887) := by
  have c29430 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29431 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29432 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_9
  simp only [← c29430, ← c29431, ← c29432] at e_468_9
  have hr := e_468_9
  linear_combination hr

theorem publicBatchWrapper86_f9013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 43) = a (.wire 50 39) * a (.virt 9888) := by
  have c29433 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29434 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29435 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_10
  simp only [← c29433, ← c29434, ← c29435] at e_468_10
  have hr := e_468_10
  linear_combination hr

theorem publicBatchWrapper86_f9014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 47) = a (.wire 50 39) * a (.virt 9889) := by
  have c29436 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29437 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29438 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_11
  simp only [← c29436, ← c29437, ← c29438] at e_468_11
  have hr := e_468_11
  linear_combination hr

theorem publicBatchWrapper86_f9015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 51) = a (.wire 50 39) * a (.virt 9891) := by
  have c29439 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29440 := (publicBatchWrapper86_copies920 a h).1
  have c29441 := (publicBatchWrapper86_copies920 a h).2.1
  have e_468_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_12
  simp only [← c29439, ← c29440, ← c29441] at e_468_12
  have hr := e_468_12
  linear_combination hr

theorem publicBatchWrapper86_f9016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 55) = a (.wire 50 39) * a (.virt 9892) := by
  have c29442 := (publicBatchWrapper86_copies920 a h).2.2.1
  have c29443 := (publicBatchWrapper86_copies920 a h).2.2.2.1
  have c29444 := (publicBatchWrapper86_copies920 a h).2.2.2.2.1
  have e_468_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_13
  simp only [← c29442, ← c29443, ← c29444] at e_468_13
  have hr := e_468_13
  linear_combination hr

theorem publicBatchWrapper86_f9017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 59) = a (.wire 50 39) * a (.virt 9893) := by
  have c29445 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.1
  have c29446 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.1
  have c29447 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.1
  have e_468_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_14
  simp only [← c29445, ← c29446, ← c29447] at e_468_14
  have hr := e_468_14
  linear_combination hr

theorem publicBatchWrapper86_f9018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 63) = a (.wire 50 39) * a (.virt 9894) := by
  have c29448 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.1
  have c29449 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.1
  have c29450 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_468_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_15
  simp only [← c29448, ← c29449, ← c29450] at e_468_15
  have hr := e_468_15
  linear_combination hr

theorem publicBatchWrapper86_f9019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 67) = a (.wire 50 39) * a (.virt 9896) := by
  have c29451 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29452 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29453 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_16
  simp only [← c29451, ← c29452, ← c29453] at e_468_16
  have hr := e_468_16
  linear_combination hr

theorem publicBatchWrapper86_f9020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 71) = a (.wire 50 39) * a (.virt 9897) := by
  have c29454 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29455 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29456 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_17
  simp only [← c29454, ← c29455, ← c29456] at e_468_17
  have hr := e_468_17
  linear_combination hr

theorem publicBatchWrapper86_f9021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 75) = a (.wire 50 39) * a (.virt 9898) := by
  have c29457 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29458 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29459 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_18
  simp only [← c29457, ← c29458, ← c29459] at e_468_18
  have hr := e_468_18
  linear_combination hr

theorem publicBatchWrapper86_f9022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 79) = a (.wire 50 39) * a (.virt 9899) := by
  have c29460 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29461 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29462 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_19
  simp only [← c29460, ← c29461, ← c29462] at e_468_19
  have hr := e_468_19
  linear_combination hr

theorem publicBatchWrapper86_f9023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 3) = a (.wire 50 39) * a (.virt 9901) := by
  have c29463 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29464 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29465 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_0
  simp only [← c29463, ← c29464, ← c29465] at e_469_0
  have hr := e_469_0
  linear_combination hr

theorem publicBatchWrapper86_f9024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 7) = a (.wire 50 39) * a (.virt 9902) := by
  have c29466 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29467 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29468 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_1
  simp only [← c29466, ← c29467, ← c29468] at e_469_1
  have hr := e_469_1
  linear_combination hr

theorem publicBatchWrapper86_f9025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 11) = a (.wire 50 39) * a (.virt 9903) := by
  have c29469 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29470 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29471 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_469_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_2
  simp only [← c29469, ← c29470, ← c29471] at e_469_2
  have hr := e_469_2
  linear_combination hr

theorem publicBatchWrapper86_f9026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 15) = a (.wire 50 39) * a (.virt 9904) := by
  have c29472 := (publicBatchWrapper86_copies921 a h).1
  have c29473 := (publicBatchWrapper86_copies921 a h).2.1
  have c29474 := (publicBatchWrapper86_copies921 a h).2.2.1
  have e_469_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_3
  simp only [← c29472, ← c29473, ← c29474] at e_469_3
  have hr := e_469_3
  linear_combination hr

theorem publicBatchWrapper86_f9027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 19) = a (.wire 50 39) * a (.virt 9906) := by
  have c29475 := (publicBatchWrapper86_copies921 a h).2.2.2.1
  have c29476 := (publicBatchWrapper86_copies921 a h).2.2.2.2.1
  have c29477 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.1
  have e_469_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_4
  simp only [← c29475, ← c29476, ← c29477] at e_469_4
  have hr := e_469_4
  linear_combination hr

theorem publicBatchWrapper86_f9028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 23) = a (.wire 50 39) * a (.virt 9907) := by
  have c29478 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.1
  have c29479 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.1
  have c29480 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.1
  have e_469_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_5
  simp only [← c29478, ← c29479, ← c29480] at e_469_5
  have hr := e_469_5
  linear_combination hr

theorem publicBatchWrapper86_f9029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 27) = a (.wire 50 39) * a (.virt 9908) := by
  have c29481 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.1
  have c29482 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29483 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_6
  simp only [← c29481, ← c29482, ← c29483] at e_469_6
  have hr := e_469_6
  linear_combination hr

theorem publicBatchWrapper86_f9030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 31) = a (.wire 50 39) * a (.virt 9909) := by
  have c29484 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29485 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29486 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_7
  simp only [← c29484, ← c29485, ← c29486] at e_469_7
  have hr := e_469_7
  linear_combination hr

theorem publicBatchWrapper86_f9031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 35) = a (.wire 50 39) * a (.virt 9911) := by
  have c29487 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29488 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29489 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_8
  simp only [← c29487, ← c29488, ← c29489] at e_469_8
  have hr := e_469_8
  linear_combination hr

theorem publicBatchWrapper86_f9032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 39) = a (.wire 50 39) * a (.virt 9912) := by
  have c29490 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29491 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29492 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_9
  simp only [← c29490, ← c29491, ← c29492] at e_469_9
  have hr := e_469_9
  linear_combination hr

theorem publicBatchWrapper86_f9033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 43) = a (.wire 50 39) * a (.virt 9913) := by
  have c29493 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29494 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29495 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_10
  simp only [← c29493, ← c29494, ← c29495] at e_469_10
  have hr := e_469_10
  linear_combination hr

theorem publicBatchWrapper86_f9034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 47) = a (.wire 50 39) * a (.virt 9914) := by
  have c29496 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29497 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29498 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_11
  simp only [← c29496, ← c29497, ← c29498] at e_469_11
  have hr := e_469_11
  linear_combination hr

theorem publicBatchWrapper86_f9035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 51) = a (.wire 50 39) * a (.virt 9916) := by
  have c29499 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29500 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29501 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_12
  simp only [← c29499, ← c29500, ← c29501] at e_469_12
  have hr := e_469_12
  linear_combination hr

theorem publicBatchWrapper86_f9036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 55) = a (.wire 50 39) * a (.virt 9917) := by
  have c29502 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29503 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29504 := (publicBatchWrapper86_copies922 a h).1
  have e_469_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_13
  simp only [← c29502, ← c29503, ← c29504] at e_469_13
  have hr := e_469_13
  linear_combination hr

theorem publicBatchWrapper86_f9037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 59) = a (.wire 50 39) * a (.virt 9918) := by
  have c29505 := (publicBatchWrapper86_copies922 a h).2.1
  have c29506 := (publicBatchWrapper86_copies922 a h).2.2.1
  have c29507 := (publicBatchWrapper86_copies922 a h).2.2.2.1
  have e_469_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_14
  simp only [← c29505, ← c29506, ← c29507] at e_469_14
  have hr := e_469_14
  linear_combination hr

theorem publicBatchWrapper86_f9038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 63) = a (.wire 50 39) * a (.virt 9919) := by
  have c29508 := (publicBatchWrapper86_copies922 a h).2.2.2.2.1
  have c29509 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.1
  have c29510 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.1
  have e_469_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_15
  simp only [← c29508, ← c29509, ← c29510] at e_469_15
  have hr := e_469_15
  linear_combination hr

theorem publicBatchWrapper86_f9039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 67) = a (.wire 50 39) * a (.virt 9921) := by
  have c29511 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.1
  have c29512 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.1
  have c29513 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.1
  have e_469_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_16
  simp only [← c29511, ← c29512, ← c29513] at e_469_16
  have hr := e_469_16
  linear_combination hr

theorem publicBatchWrapper86_f9040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 71) = a (.wire 50 39) * a (.virt 9922) := by
  have c29514 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29515 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29516 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_17
  simp only [← c29514, ← c29515, ← c29516] at e_469_17
  have hr := e_469_17
  linear_combination hr

theorem publicBatchWrapper86_f9041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 75) = a (.wire 50 39) * a (.virt 9923) := by
  have c29517 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29518 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29519 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_18
  simp only [← c29517, ← c29518, ← c29519] at e_469_18
  have hr := e_469_18
  linear_combination hr

theorem publicBatchWrapper86_f9042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 79) = a (.wire 50 39) * a (.virt 9924) := by
  have c29520 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29521 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29522 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_19
  simp only [← c29520, ← c29521, ← c29522] at e_469_19
  have hr := e_469_19
  linear_combination hr

theorem publicBatchWrapper86_f9043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 3) = a (.wire 50 39) * a (.virt 9926) := by
  have c29523 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29524 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29525 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_0
  simp only [← c29523, ← c29524, ← c29525] at e_470_0
  have hr := e_470_0
  linear_combination hr

theorem publicBatchWrapper86_f9044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 7) = a (.wire 50 39) * a (.virt 9927) := by
  have c29526 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29527 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29528 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_1
  simp only [← c29526, ← c29527, ← c29528] at e_470_1
  have hr := e_470_1
  linear_combination hr

theorem publicBatchWrapper86_f9045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 11) = a (.wire 50 39) * a (.virt 9928) := by
  have c29529 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29530 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29531 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_2
  simp only [← c29529, ← c29530, ← c29531] at e_470_2
  have hr := e_470_2
  linear_combination hr

theorem publicBatchWrapper86_f9046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 15) = a (.wire 50 39) * a (.virt 9929) := by
  have c29532 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29533 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29534 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_3
  simp only [← c29532, ← c29533, ← c29534] at e_470_3
  have hr := e_470_3
  linear_combination hr

theorem publicBatchWrapper86_f9047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 19) = a (.wire 50 39) * a (.virt 9931) := by
  have c29535 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29536 := (publicBatchWrapper86_copies923 a h).1
  have c29537 := (publicBatchWrapper86_copies923 a h).2.1
  have e_470_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_4
  simp only [← c29535, ← c29536, ← c29537] at e_470_4
  have hr := e_470_4
  linear_combination hr

theorem publicBatchWrapper86_f9048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 23) = a (.wire 50 39) * a (.virt 9932) := by
  have c29538 := (publicBatchWrapper86_copies923 a h).2.2.1
  have c29539 := (publicBatchWrapper86_copies923 a h).2.2.2.1
  have c29540 := (publicBatchWrapper86_copies923 a h).2.2.2.2.1
  have e_470_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_5
  simp only [← c29538, ← c29539, ← c29540] at e_470_5
  have hr := e_470_5
  linear_combination hr

theorem publicBatchWrapper86_f9049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 27) = a (.wire 50 39) * a (.virt 9933) := by
  have c29541 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.1
  have c29542 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.1
  have c29543 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.1
  have e_470_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_6
  simp only [← c29541, ← c29542, ← c29543] at e_470_6
  have hr := e_470_6
  linear_combination hr

theorem publicBatchWrapper86_f9050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 31) = a (.wire 50 39) * a (.virt 9934) := by
  have c29544 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.1
  have c29545 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.1
  have c29546 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_470_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_7
  simp only [← c29544, ← c29545, ← c29546] at e_470_7
  have hr := e_470_7
  linear_combination hr

theorem publicBatchWrapper86_f9051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 35) = a (.wire 50 39) * a (.virt 9936) := by
  have c29547 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29548 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29549 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_8
  simp only [← c29547, ← c29548, ← c29549] at e_470_8
  have hr := e_470_8
  linear_combination hr

theorem publicBatchWrapper86_f9052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 39) = a (.wire 50 39) * a (.virt 9937) := by
  have c29550 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29551 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29552 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_9
  simp only [← c29550, ← c29551, ← c29552] at e_470_9
  have hr := e_470_9
  linear_combination hr

theorem publicBatchWrapper86_f9053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 43) = a (.wire 50 39) * a (.virt 9938) := by
  have c29553 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29554 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29555 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_10
  simp only [← c29553, ← c29554, ← c29555] at e_470_10
  have hr := e_470_10
  linear_combination hr

theorem publicBatchWrapper86_f9054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 47) = a (.wire 50 39) * a (.virt 9939) := by
  have c29556 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29557 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29558 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_11
  simp only [← c29556, ← c29557, ← c29558] at e_470_11
  have hr := e_470_11
  linear_combination hr

theorem publicBatchWrapper86_f9055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 51) = a (.wire 50 39) * a (.virt 9941) := by
  have c29559 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29560 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29561 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_12
  simp only [← c29559, ← c29560, ← c29561] at e_470_12
  have hr := e_470_12
  linear_combination hr

theorem publicBatchWrapper86_f9056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 55) = a (.wire 50 39) * a (.virt 9942) := by
  have c29562 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29563 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29564 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_13
  simp only [← c29562, ← c29563, ← c29564] at e_470_13
  have hr := e_470_13
  linear_combination hr

theorem publicBatchWrapper86_f9057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 59) = a (.wire 50 39) * a (.virt 9943) := by
  have c29565 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29566 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29567 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_470_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_14
  simp only [← c29565, ← c29566, ← c29567] at e_470_14
  have hr := e_470_14
  linear_combination hr

theorem publicBatchWrapper86_f9058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 63) = a (.wire 50 39) * a (.virt 9944) := by
  have c29568 := (publicBatchWrapper86_copies924 a h).1
  have c29569 := (publicBatchWrapper86_copies924 a h).2.1
  have c29570 := (publicBatchWrapper86_copies924 a h).2.2.1
  have e_470_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_15
  simp only [← c29568, ← c29569, ← c29570] at e_470_15
  have hr := e_470_15
  linear_combination hr

theorem publicBatchWrapper86_f9059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 67) = a (.wire 50 39) * a (.virt 9946) := by
  have c29571 := (publicBatchWrapper86_copies924 a h).2.2.2.1
  have c29572 := (publicBatchWrapper86_copies924 a h).2.2.2.2.1
  have c29573 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.1
  have e_470_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_16
  simp only [← c29571, ← c29572, ← c29573] at e_470_16
  have hr := e_470_16
  linear_combination hr

theorem publicBatchWrapper86_f9060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 71) = a (.wire 50 39) * a (.virt 9947) := by
  have c29574 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.1
  have c29575 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.1
  have c29576 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.1
  have e_470_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_17
  simp only [← c29574, ← c29575, ← c29576] at e_470_17
  have hr := e_470_17
  linear_combination hr

theorem publicBatchWrapper86_f9061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 75) = a (.wire 50 39) * a (.virt 9948) := by
  have c29577 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.1
  have c29578 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29579 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_18
  simp only [← c29577, ← c29578, ← c29579] at e_470_18
  have hr := e_470_18
  linear_combination hr

theorem publicBatchWrapper86_f9062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 79) = a (.wire 50 39) * a (.virt 9949) := by
  have c29580 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29581 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29582 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_19
  simp only [← c29580, ← c29581, ← c29582] at e_470_19
  have hr := e_470_19
  linear_combination hr

theorem publicBatchWrapper86_f9063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 3) = a (.wire 50 39) * a (.virt 9951) := by
  have c29583 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29584 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29585 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_0
  simp only [← c29583, ← c29584, ← c29585] at e_471_0
  have hr := e_471_0
  linear_combination hr

theorem publicBatchWrapper86_f9064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 7) = a (.wire 50 39) * a (.virt 9952) := by
  have c29586 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29587 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29588 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_1
  simp only [← c29586, ← c29587, ← c29588] at e_471_1
  have hr := e_471_1
  linear_combination hr

theorem publicBatchWrapper86_f9065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 11) = a (.wire 50 39) * a (.virt 9953) := by
  have c29589 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29590 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29591 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_2
  simp only [← c29589, ← c29590, ← c29591] at e_471_2
  have hr := e_471_2
  linear_combination hr

theorem publicBatchWrapper86_f9066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 15) = a (.wire 50 39) * a (.virt 9954) := by
  have c29592 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29593 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29594 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_3
  simp only [← c29592, ← c29593, ← c29594] at e_471_3
  have hr := e_471_3
  linear_combination hr

theorem publicBatchWrapper86_f9067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 19) = a (.wire 50 39) * a (.virt 9956) := by
  have c29595 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29596 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29597 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_4
  simp only [← c29595, ← c29596, ← c29597] at e_471_4
  have hr := e_471_4
  linear_combination hr

theorem publicBatchWrapper86_f9068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 23) = a (.wire 50 39) * a (.virt 9957) := by
  have c29598 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29599 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29600 := (publicBatchWrapper86_copies925 a h).1
  have e_471_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_5
  simp only [← c29598, ← c29599, ← c29600] at e_471_5
  have hr := e_471_5
  linear_combination hr

theorem publicBatchWrapper86_f9069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 27) = a (.wire 50 39) * a (.virt 9958) := by
  have c29601 := (publicBatchWrapper86_copies925 a h).2.1
  have c29602 := (publicBatchWrapper86_copies925 a h).2.2.1
  have c29603 := (publicBatchWrapper86_copies925 a h).2.2.2.1
  have e_471_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_6
  simp only [← c29601, ← c29602, ← c29603] at e_471_6
  have hr := e_471_6
  linear_combination hr

theorem publicBatchWrapper86_f9070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 31) = a (.wire 50 39) * a (.virt 9959) := by
  have c29604 := (publicBatchWrapper86_copies925 a h).2.2.2.2.1
  have c29605 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.1
  have c29606 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.1
  have e_471_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_7
  simp only [← c29604, ← c29605, ← c29606] at e_471_7
  have hr := e_471_7
  linear_combination hr

theorem publicBatchWrapper86_f9071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 35) = a (.wire 50 39) * a (.virt 9961) := by
  have c29607 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.1
  have c29608 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.1
  have c29609 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.1
  have e_471_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_8
  simp only [← c29607, ← c29608, ← c29609] at e_471_8
  have hr := e_471_8
  linear_combination hr

theorem publicBatchWrapper86_f9072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 39) = a (.wire 50 39) * a (.virt 9962) := by
  have c29610 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29611 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29612 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_9
  simp only [← c29610, ← c29611, ← c29612] at e_471_9
  have hr := e_471_9
  linear_combination hr

theorem publicBatchWrapper86_f9073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 43) = a (.wire 50 39) * a (.virt 9963) := by
  have c29613 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29614 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29615 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_10
  simp only [← c29613, ← c29614, ← c29615] at e_471_10
  have hr := e_471_10
  linear_combination hr

theorem publicBatchWrapper86_f9074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 47) = a (.wire 50 39) * a (.virt 9964) := by
  have c29616 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29617 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29618 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_11
  simp only [← c29616, ← c29617, ← c29618] at e_471_11
  have hr := e_471_11
  linear_combination hr

theorem publicBatchWrapper86_f9075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 51) = a (.wire 50 39) * a (.virt 9966) := by
  have c29619 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29620 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29621 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_12
  simp only [← c29619, ← c29620, ← c29621] at e_471_12
  have hr := e_471_12
  linear_combination hr

theorem publicBatchWrapper86_f9076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 55) = a (.wire 50 39) * a (.virt 9967) := by
  have c29622 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29623 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29624 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_13
  simp only [← c29622, ← c29623, ← c29624] at e_471_13
  have hr := e_471_13
  linear_combination hr

theorem publicBatchWrapper86_f9077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 59) = a (.wire 50 39) * a (.virt 9968) := by
  have c29625 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29626 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29627 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_14
  simp only [← c29625, ← c29626, ← c29627] at e_471_14
  have hr := e_471_14
  linear_combination hr

theorem publicBatchWrapper86_f9078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 63) = a (.wire 50 39) * a (.virt 9969) := by
  have c29628 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29629 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29630 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_15
  simp only [← c29628, ← c29629, ← c29630] at e_471_15
  have hr := e_471_15
  linear_combination hr

theorem publicBatchWrapper86_f9079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 67) = a (.wire 50 75) * a (.virt 10011) := by
  have c29631 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29632 := (publicBatchWrapper86_copies926 a h).1
  have c29633 := (publicBatchWrapper86_copies926 a h).2.1
  have e_471_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_16
  simp only [← c29631, ← c29632, ← c29633] at e_471_16
  have hr := e_471_16
  linear_combination hr

theorem publicBatchWrapper86_f9080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 71) = a (.wire 50 75) * a (.virt 10012) := by
  have c29634 := (publicBatchWrapper86_copies926 a h).2.2.1
  have c29635 := (publicBatchWrapper86_copies926 a h).2.2.2.1
  have c29636 := (publicBatchWrapper86_copies926 a h).2.2.2.2.1
  have e_471_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_17
  simp only [← c29634, ← c29635, ← c29636] at e_471_17
  have hr := e_471_17
  linear_combination hr

theorem publicBatchWrapper86_f9081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 75) = a (.wire 50 75) * a (.virt 10013) := by
  have c29637 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.1
  have c29638 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.1
  have c29639 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.1
  have e_471_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_18
  simp only [← c29637, ← c29638, ← c29639] at e_471_18
  have hr := e_471_18
  linear_combination hr

theorem publicBatchWrapper86_f9082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 79) = a (.wire 50 75) * a (.virt 10014) := by
  have c29640 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.1
  have c29641 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.1
  have c29642 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_471_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_19
  simp only [← c29640, ← c29641, ← c29642] at e_471_19
  have hr := e_471_19
  linear_combination hr

theorem publicBatchWrapper86_f9083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 3) = a (.wire 50 75) * a (.virt 10016) := by
  have c29643 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29644 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29645 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_0
  simp only [← c29643, ← c29644, ← c29645] at e_472_0
  have hr := e_472_0
  linear_combination hr

theorem publicBatchWrapper86_f9084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 7) = a (.wire 50 75) * a (.virt 10017) := by
  have c29646 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29647 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29648 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_1
  simp only [← c29646, ← c29647, ← c29648] at e_472_1
  have hr := e_472_1
  linear_combination hr

theorem publicBatchWrapper86_f9085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 11) = a (.wire 50 75) * a (.virt 10018) := by
  have c29649 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29650 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29651 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_2
  simp only [← c29649, ← c29650, ← c29651] at e_472_2
  have hr := e_472_2
  linear_combination hr

theorem publicBatchWrapper86_f9086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 15) = a (.wire 50 75) * a (.virt 10019) := by
  have c29652 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29653 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29654 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_3
  simp only [← c29652, ← c29653, ← c29654] at e_472_3
  have hr := e_472_3
  linear_combination hr

theorem publicBatchWrapper86_f9087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 19) = a (.wire 50 75) * a (.virt 10021) := by
  have c29655 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29656 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29657 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_4
  simp only [← c29655, ← c29656, ← c29657] at e_472_4
  have hr := e_472_4
  linear_combination hr

theorem publicBatchWrapper86_f9088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 23) = a (.wire 50 75) * a (.virt 10022) := by
  have c29658 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29659 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29660 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_5
  simp only [← c29658, ← c29659, ← c29660] at e_472_5
  have hr := e_472_5
  linear_combination hr

theorem publicBatchWrapper86_f9089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 27) = a (.wire 50 75) * a (.virt 10023) := by
  have c29661 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29662 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29663 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_472_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_6
  simp only [← c29661, ← c29662, ← c29663] at e_472_6
  have hr := e_472_6
  linear_combination hr

theorem publicBatchWrapper86_f9090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 31) = a (.wire 50 75) * a (.virt 10024) := by
  have c29664 := (publicBatchWrapper86_copies927 a h).1
  have c29665 := (publicBatchWrapper86_copies927 a h).2.1
  have c29666 := (publicBatchWrapper86_copies927 a h).2.2.1
  have e_472_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_7
  simp only [← c29664, ← c29665, ← c29666] at e_472_7
  have hr := e_472_7
  linear_combination hr

theorem publicBatchWrapper86_f9091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 35) = a (.wire 50 75) * a (.virt 10026) := by
  have c29667 := (publicBatchWrapper86_copies927 a h).2.2.2.1
  have c29668 := (publicBatchWrapper86_copies927 a h).2.2.2.2.1
  have c29669 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.1
  have e_472_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_8
  simp only [← c29667, ← c29668, ← c29669] at e_472_8
  have hr := e_472_8
  linear_combination hr

theorem publicBatchWrapper86_f9092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 39) = a (.wire 50 75) * a (.virt 10027) := by
  have c29670 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.1
  have c29671 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.1
  have c29672 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.1
  have e_472_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_9
  simp only [← c29670, ← c29671, ← c29672] at e_472_9
  have hr := e_472_9
  linear_combination hr

theorem publicBatchWrapper86_f9093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 43) = a (.wire 50 75) * a (.virt 10028) := by
  have c29673 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.1
  have c29674 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29675 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_10
  simp only [← c29673, ← c29674, ← c29675] at e_472_10
  have hr := e_472_10
  linear_combination hr

theorem publicBatchWrapper86_f9094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 47) = a (.wire 50 75) * a (.virt 10029) := by
  have c29676 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29677 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29678 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_11
  simp only [← c29676, ← c29677, ← c29678] at e_472_11
  have hr := e_472_11
  linear_combination hr

theorem publicBatchWrapper86_f9095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 51) = a (.wire 50 75) * a (.virt 10031) := by
  have c29679 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29680 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29681 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_12
  simp only [← c29679, ← c29680, ← c29681] at e_472_12
  have hr := e_472_12
  linear_combination hr

theorem publicBatchWrapper86_f9096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 55) = a (.wire 50 75) * a (.virt 10032) := by
  have c29682 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29683 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29684 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_13
  simp only [← c29682, ← c29683, ← c29684] at e_472_13
  have hr := e_472_13
  linear_combination hr

theorem publicBatchWrapper86_f9097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 59) = a (.wire 50 75) * a (.virt 10033) := by
  have c29685 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29686 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29687 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_14
  simp only [← c29685, ← c29686, ← c29687] at e_472_14
  have hr := e_472_14
  linear_combination hr

theorem publicBatchWrapper86_f9098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 63) = a (.wire 50 75) * a (.virt 10034) := by
  have c29688 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29689 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29690 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_15
  simp only [← c29688, ← c29689, ← c29690] at e_472_15
  have hr := e_472_15
  linear_combination hr

theorem publicBatchWrapper86_f9099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 67) = a (.wire 50 75) * a (.virt 10036) := by
  have c29691 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29692 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29693 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_16
  simp only [← c29691, ← c29692, ← c29693] at e_472_16
  have hr := e_472_16
  linear_combination hr

theorem publicBatchWrapper86_f9100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 71) = a (.wire 50 75) * a (.virt 10037) := by
  have c29694 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29695 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29696 := (publicBatchWrapper86_copies928 a h).1
  have e_472_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_17
  simp only [← c29694, ← c29695, ← c29696] at e_472_17
  have hr := e_472_17
  linear_combination hr

theorem publicBatchWrapper86_f9101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 75) = a (.wire 50 75) * a (.virt 10038) := by
  have c29697 := (publicBatchWrapper86_copies928 a h).2.1
  have c29698 := (publicBatchWrapper86_copies928 a h).2.2.1
  have c29699 := (publicBatchWrapper86_copies928 a h).2.2.2.1
  have e_472_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_18
  simp only [← c29697, ← c29698, ← c29699] at e_472_18
  have hr := e_472_18
  linear_combination hr

theorem publicBatchWrapper86_f9102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 79) = a (.wire 50 75) * a (.virt 10039) := by
  have c29700 := (publicBatchWrapper86_copies928 a h).2.2.2.2.1
  have c29701 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.1
  have c29702 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.1
  have e_472_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_19
  simp only [← c29700, ← c29701, ← c29702] at e_472_19
  have hr := e_472_19
  linear_combination hr

theorem publicBatchWrapper86_f9103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 3) = a (.wire 50 75) * a (.virt 10041) := by
  have c29703 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.1
  have c29704 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.1
  have c29705 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.1
  have e_473_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_0
  simp only [← c29703, ← c29704, ← c29705] at e_473_0
  have hr := e_473_0
  linear_combination hr

theorem publicBatchWrapper86_f9104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 7) = a (.wire 50 75) * a (.virt 10042) := by
  have c29706 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29707 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29708 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_1
  simp only [← c29706, ← c29707, ← c29708] at e_473_1
  have hr := e_473_1
  linear_combination hr

theorem publicBatchWrapper86_f9105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 11) = a (.wire 50 75) * a (.virt 10043) := by
  have c29709 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29710 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29711 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_2
  simp only [← c29709, ← c29710, ← c29711] at e_473_2
  have hr := e_473_2
  linear_combination hr

theorem publicBatchWrapper86_f9106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 15) = a (.wire 50 75) * a (.virt 10044) := by
  have c29712 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29713 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29714 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_3
  simp only [← c29712, ← c29713, ← c29714] at e_473_3
  have hr := e_473_3
  linear_combination hr

theorem publicBatchWrapper86_f9107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 19) = a (.wire 50 75) * a (.virt 10046) := by
  have c29715 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29716 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29717 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_4
  simp only [← c29715, ← c29716, ← c29717] at e_473_4
  have hr := e_473_4
  linear_combination hr

theorem publicBatchWrapper86_f9108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 23) = a (.wire 50 75) * a (.virt 10047) := by
  have c29718 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29719 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29720 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_5
  simp only [← c29718, ← c29719, ← c29720] at e_473_5
  have hr := e_473_5
  linear_combination hr

theorem publicBatchWrapper86_f9109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 27) = a (.wire 50 75) * a (.virt 10048) := by
  have c29721 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29722 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29723 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_6
  simp only [← c29721, ← c29722, ← c29723] at e_473_6
  have hr := e_473_6
  linear_combination hr

theorem publicBatchWrapper86_f9110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 31) = a (.wire 50 75) * a (.virt 10049) := by
  have c29724 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29725 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29726 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_7
  simp only [← c29724, ← c29725, ← c29726] at e_473_7
  have hr := e_473_7
  linear_combination hr

theorem publicBatchWrapper86_f9111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 35) = a (.wire 50 75) * a (.virt 10051) := by
  have c29727 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29728 := (publicBatchWrapper86_copies929 a h).1
  have c29729 := (publicBatchWrapper86_copies929 a h).2.1
  have e_473_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_8
  simp only [← c29727, ← c29728, ← c29729] at e_473_8
  have hr := e_473_8
  linear_combination hr

theorem publicBatchWrapper86_f9112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 39) = a (.wire 50 75) * a (.virt 10052) := by
  have c29730 := (publicBatchWrapper86_copies929 a h).2.2.1
  have c29731 := (publicBatchWrapper86_copies929 a h).2.2.2.1
  have c29732 := (publicBatchWrapper86_copies929 a h).2.2.2.2.1
  have e_473_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_9
  simp only [← c29730, ← c29731, ← c29732] at e_473_9
  have hr := e_473_9
  linear_combination hr

theorem publicBatchWrapper86_f9113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 43) = a (.wire 50 75) * a (.virt 10053) := by
  have c29733 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.1
  have c29734 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.1
  have c29735 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.1
  have e_473_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_10
  simp only [← c29733, ← c29734, ← c29735] at e_473_10
  have hr := e_473_10
  linear_combination hr

theorem publicBatchWrapper86_f9114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 47) = a (.wire 50 75) * a (.virt 10054) := by
  have c29736 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.1
  have c29737 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.1
  have c29738 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_473_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_11
  simp only [← c29736, ← c29737, ← c29738] at e_473_11
  have hr := e_473_11
  linear_combination hr

theorem publicBatchWrapper86_f9115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 51) = a (.wire 50 75) * a (.virt 10056) := by
  have c29739 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29740 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29741 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_12
  simp only [← c29739, ← c29740, ← c29741] at e_473_12
  have hr := e_473_12
  linear_combination hr

theorem publicBatchWrapper86_f9116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 55) = a (.wire 50 75) * a (.virt 10057) := by
  have c29742 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29743 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29744 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_13
  simp only [← c29742, ← c29743, ← c29744] at e_473_13
  have hr := e_473_13
  linear_combination hr

theorem publicBatchWrapper86_f9117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 59) = a (.wire 50 75) * a (.virt 10058) := by
  have c29745 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29746 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29747 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_14
  simp only [← c29745, ← c29746, ← c29747] at e_473_14
  have hr := e_473_14
  linear_combination hr

theorem publicBatchWrapper86_f9118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 63) = a (.wire 50 75) * a (.virt 10059) := by
  have c29748 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29749 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29750 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_15
  simp only [← c29748, ← c29749, ← c29750] at e_473_15
  have hr := e_473_15
  linear_combination hr

theorem publicBatchWrapper86_f9119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 67) = a (.wire 50 75) * a (.virt 10061) := by
  have c29751 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29752 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29753 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_16
  simp only [← c29751, ← c29752, ← c29753] at e_473_16
  have hr := e_473_16
  linear_combination hr

theorem publicBatchWrapper86_f9120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 71) = a (.wire 50 75) * a (.virt 10062) := by
  have c29754 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29755 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29756 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_17
  simp only [← c29754, ← c29755, ← c29756] at e_473_17
  have hr := e_473_17
  linear_combination hr

theorem publicBatchWrapper86_f9121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 75) = a (.wire 50 75) * a (.virt 10063) := by
  have c29757 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29758 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29759 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_473_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_18
  simp only [← c29757, ← c29758, ← c29759] at e_473_18
  have hr := e_473_18
  linear_combination hr

theorem publicBatchWrapper86_f9122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 79) = a (.wire 50 75) * a (.virt 10064) := by
  have c29760 := (publicBatchWrapper86_copies930 a h).1
  have c29761 := (publicBatchWrapper86_copies930 a h).2.1
  have c29762 := (publicBatchWrapper86_copies930 a h).2.2.1
  have e_473_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_19
  simp only [← c29760, ← c29761, ← c29762] at e_473_19
  have hr := e_473_19
  linear_combination hr

theorem publicBatchWrapper86_f9123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 3) = a (.wire 50 75) * a (.virt 10066) := by
  have c29763 := (publicBatchWrapper86_copies930 a h).2.2.2.1
  have c29764 := (publicBatchWrapper86_copies930 a h).2.2.2.2.1
  have c29765 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.1
  have e_474_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_0
  simp only [← c29763, ← c29764, ← c29765] at e_474_0
  have hr := e_474_0
  linear_combination hr

theorem publicBatchWrapper86_f9124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 7) = a (.wire 50 75) * a (.virt 10067) := by
  have c29766 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.1
  have c29767 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.1
  have c29768 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.1
  have e_474_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_1
  simp only [← c29766, ← c29767, ← c29768] at e_474_1
  have hr := e_474_1
  linear_combination hr

theorem publicBatchWrapper86_f9125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 11) = a (.wire 50 75) * a (.virt 10068) := by
  have c29769 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.1
  have c29770 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29771 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_2
  simp only [← c29769, ← c29770, ← c29771] at e_474_2
  have hr := e_474_2
  linear_combination hr

theorem publicBatchWrapper86_f9126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 15) = a (.wire 50 75) * a (.virt 10069) := by
  have c29772 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29773 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29774 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_3
  simp only [← c29772, ← c29773, ← c29774] at e_474_3
  have hr := e_474_3
  linear_combination hr

theorem publicBatchWrapper86_f9127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 19) = a (.wire 50 75) * a (.virt 10071) := by
  have c29775 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29776 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29777 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_4
  simp only [← c29775, ← c29776, ← c29777] at e_474_4
  have hr := e_474_4
  linear_combination hr

theorem publicBatchWrapper86_f9128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 23) = a (.wire 50 75) * a (.virt 10072) := by
  have c29778 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29779 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29780 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_5
  simp only [← c29778, ← c29779, ← c29780] at e_474_5
  have hr := e_474_5
  linear_combination hr

theorem publicBatchWrapper86_f9129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 27) = a (.wire 50 75) * a (.virt 10073) := by
  have c29781 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29782 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29783 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_6
  simp only [← c29781, ← c29782, ← c29783] at e_474_6
  have hr := e_474_6
  linear_combination hr

theorem publicBatchWrapper86_f9130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 31) = a (.wire 50 75) * a (.virt 10074) := by
  have c29784 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29785 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29786 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_7
  simp only [← c29784, ← c29785, ← c29786] at e_474_7
  have hr := e_474_7
  linear_combination hr

theorem publicBatchWrapper86_f9131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 35) = a (.wire 50 75) * a (.virt 10076) := by
  have c29787 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29788 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29789 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_8
  simp only [← c29787, ← c29788, ← c29789] at e_474_8
  have hr := e_474_8
  linear_combination hr

theorem publicBatchWrapper86_f9132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 39) = a (.wire 50 75) * a (.virt 10077) := by
  have c29790 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29791 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29792 := (publicBatchWrapper86_copies931 a h).1
  have e_474_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_9
  simp only [← c29790, ← c29791, ← c29792] at e_474_9
  have hr := e_474_9
  linear_combination hr

theorem publicBatchWrapper86_f9133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 43) = a (.wire 50 75) * a (.virt 10078) := by
  have c29793 := (publicBatchWrapper86_copies931 a h).2.1
  have c29794 := (publicBatchWrapper86_copies931 a h).2.2.1
  have c29795 := (publicBatchWrapper86_copies931 a h).2.2.2.1
  have e_474_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_10
  simp only [← c29793, ← c29794, ← c29795] at e_474_10
  have hr := e_474_10
  linear_combination hr

theorem publicBatchWrapper86_f9134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 47) = a (.wire 50 75) * a (.virt 10079) := by
  have c29796 := (publicBatchWrapper86_copies931 a h).2.2.2.2.1
  have c29797 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.1
  have c29798 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.1
  have e_474_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_11
  simp only [← c29796, ← c29797, ← c29798] at e_474_11
  have hr := e_474_11
  linear_combination hr

theorem publicBatchWrapper86_f9135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 51) = a (.wire 50 75) * a (.virt 10081) := by
  have c29799 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.1
  have c29800 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.1
  have c29801 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.1
  have e_474_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_12
  simp only [← c29799, ← c29800, ← c29801] at e_474_12
  have hr := e_474_12
  linear_combination hr

theorem publicBatchWrapper86_f9136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 55) = a (.wire 50 75) * a (.virt 10082) := by
  have c29802 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29803 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29804 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_13
  simp only [← c29802, ← c29803, ← c29804] at e_474_13
  have hr := e_474_13
  linear_combination hr

theorem publicBatchWrapper86_f9137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 59) = a (.wire 50 75) * a (.virt 10083) := by
  have c29805 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29806 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29807 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_14
  simp only [← c29805, ← c29806, ← c29807] at e_474_14
  have hr := e_474_14
  linear_combination hr

theorem publicBatchWrapper86_f9138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 63) = a (.wire 50 75) * a (.virt 10084) := by
  have c29808 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29809 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29810 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_15
  simp only [← c29808, ← c29809, ← c29810] at e_474_15
  have hr := e_474_15
  linear_combination hr

theorem publicBatchWrapper86_f9139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 67) = a (.wire 50 75) * a (.virt 10086) := by
  have c29811 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29812 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29813 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_16
  simp only [← c29811, ← c29812, ← c29813] at e_474_16
  have hr := e_474_16
  linear_combination hr

theorem publicBatchWrapper86_f9140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 71) = a (.wire 50 75) * a (.virt 10087) := by
  have c29814 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29815 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29816 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_17
  simp only [← c29814, ← c29815, ← c29816] at e_474_17
  have hr := e_474_17
  linear_combination hr

theorem publicBatchWrapper86_f9141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 75) = a (.wire 50 75) * a (.virt 10088) := by
  have c29817 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29818 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29819 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_18
  simp only [← c29817, ← c29818, ← c29819] at e_474_18
  have hr := e_474_18
  linear_combination hr

theorem publicBatchWrapper86_f9142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 79) = a (.wire 50 75) * a (.virt 10089) := by
  have c29820 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29821 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29822 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_19
  simp only [← c29820, ← c29821, ← c29822] at e_474_19
  have hr := e_474_19
  linear_combination hr

theorem publicBatchWrapper86_f9143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 3) = a (.wire 50 75) * a (.virt 10091) := by
  have c29823 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29824 := (publicBatchWrapper86_copies932 a h).1
  have c29825 := (publicBatchWrapper86_copies932 a h).2.1
  have e_475_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_0
  simp only [← c29823, ← c29824, ← c29825] at e_475_0
  have hr := e_475_0
  linear_combination hr

theorem publicBatchWrapper86_f9144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 7) = a (.wire 50 75) * a (.virt 10092) := by
  have c29826 := (publicBatchWrapper86_copies932 a h).2.2.1
  have c29827 := (publicBatchWrapper86_copies932 a h).2.2.2.1
  have c29828 := (publicBatchWrapper86_copies932 a h).2.2.2.2.1
  have e_475_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_1
  simp only [← c29826, ← c29827, ← c29828] at e_475_1
  have hr := e_475_1
  linear_combination hr

theorem publicBatchWrapper86_f9145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 11) = a (.wire 50 75) * a (.virt 10093) := by
  have c29829 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.1
  have c29830 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.1
  have c29831 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.1
  have e_475_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_2
  simp only [← c29829, ← c29830, ← c29831] at e_475_2
  have hr := e_475_2
  linear_combination hr

theorem publicBatchWrapper86_f9146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 15) = a (.wire 50 75) * a (.virt 10094) := by
  have c29832 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.1
  have c29833 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.1
  have c29834 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_475_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_3
  simp only [← c29832, ← c29833, ← c29834] at e_475_3
  have hr := e_475_3
  linear_combination hr

theorem publicBatchWrapper86_f9147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 19) = a (.wire 50 75) * a (.virt 10096) := by
  have c29835 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29836 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29837 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_4
  simp only [← c29835, ← c29836, ← c29837] at e_475_4
  have hr := e_475_4
  linear_combination hr

theorem publicBatchWrapper86_f9148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 23) = a (.wire 50 75) * a (.virt 10097) := by
  have c29838 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29839 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29840 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_5
  simp only [← c29838, ← c29839, ← c29840] at e_475_5
  have hr := e_475_5
  linear_combination hr

theorem publicBatchWrapper86_f9149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 27) = a (.wire 50 75) * a (.virt 10098) := by
  have c29841 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29842 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29843 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_6
  simp only [← c29841, ← c29842, ← c29843] at e_475_6
  have hr := e_475_6
  linear_combination hr

theorem publicBatchWrapper86_f9150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 31) = a (.wire 50 75) * a (.virt 10099) := by
  have c29844 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29845 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29846 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_7
  simp only [← c29844, ← c29845, ← c29846] at e_475_7
  have hr := e_475_7
  linear_combination hr

theorem publicBatchWrapper86_f9151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 35) = a (.wire 50 75) * a (.virt 10101) := by
  have c29847 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29848 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29849 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_8
  simp only [← c29847, ← c29848, ← c29849] at e_475_8
  have hr := e_475_8
  linear_combination hr

theorem publicBatchWrapper86_f9152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 39) = a (.wire 50 75) * a (.virt 10102) := by
  have c29850 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29851 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29852 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_9
  simp only [← c29850, ← c29851, ← c29852] at e_475_9
  have hr := e_475_9
  linear_combination hr

theorem publicBatchWrapper86_f9153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 43) = a (.wire 50 75) * a (.virt 10103) := by
  have c29853 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29854 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29855 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_475_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_10
  simp only [← c29853, ← c29854, ← c29855] at e_475_10
  have hr := e_475_10
  linear_combination hr

theorem publicBatchWrapper86_f9154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 47) = a (.wire 50 75) * a (.virt 10104) := by
  have c29856 := (publicBatchWrapper86_copies933 a h).1
  have c29857 := (publicBatchWrapper86_copies933 a h).2.1
  have c29858 := (publicBatchWrapper86_copies933 a h).2.2.1
  have e_475_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_11
  simp only [← c29856, ← c29857, ← c29858] at e_475_11
  have hr := e_475_11
  linear_combination hr

theorem publicBatchWrapper86_f9155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 51) = a (.wire 50 75) * a (.virt 10106) := by
  have c29859 := (publicBatchWrapper86_copies933 a h).2.2.2.1
  have c29860 := (publicBatchWrapper86_copies933 a h).2.2.2.2.1
  have c29861 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.1
  have e_475_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_12
  simp only [← c29859, ← c29860, ← c29861] at e_475_12
  have hr := e_475_12
  linear_combination hr

theorem publicBatchWrapper86_f9156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 55) = a (.wire 50 75) * a (.virt 10107) := by
  have c29862 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.1
  have c29863 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.1
  have c29864 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.1
  have e_475_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_13
  simp only [← c29862, ← c29863, ← c29864] at e_475_13
  have hr := e_475_13
  linear_combination hr

theorem publicBatchWrapper86_f9157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 59) = a (.wire 50 75) * a (.virt 10108) := by
  have c29865 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.1
  have c29866 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29867 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_14
  simp only [← c29865, ← c29866, ← c29867] at e_475_14
  have hr := e_475_14
  linear_combination hr

theorem publicBatchWrapper86_f9158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 63) = a (.wire 50 75) * a (.virt 10109) := by
  have c29868 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29869 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29870 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_15
  simp only [← c29868, ← c29869, ← c29870] at e_475_15
  have hr := e_475_15
  linear_combination hr

theorem publicBatchWrapper86_f9159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 67) = a (.wire 50 75) * a (.virt 10111) := by
  have c29871 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29872 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29873 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_16
  simp only [← c29871, ← c29872, ← c29873] at e_475_16
  have hr := e_475_16
  linear_combination hr

theorem publicBatchWrapper86_f9160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 71) = a (.wire 50 75) * a (.virt 10112) := by
  have c29874 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29875 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29876 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_17
  simp only [← c29874, ← c29875, ← c29876] at e_475_17
  have hr := e_475_17
  linear_combination hr

theorem publicBatchWrapper86_f9161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 75) = a (.wire 50 75) * a (.virt 10113) := by
  have c29877 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29878 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29879 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_18
  simp only [← c29877, ← c29878, ← c29879] at e_475_18
  have hr := e_475_18
  linear_combination hr

theorem publicBatchWrapper86_f9162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 79) = a (.wire 50 75) * a (.virt 10114) := by
  have c29880 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29881 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29882 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_19
  simp only [← c29880, ← c29881, ← c29882] at e_475_19
  have hr := e_475_19
  linear_combination hr

theorem publicBatchWrapper86_f9163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 3) = a (.wire 50 75) * a (.virt 10116) := by
  have c29883 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29884 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29885 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_0
  simp only [← c29883, ← c29884, ← c29885] at e_476_0
  have hr := e_476_0
  linear_combination hr

theorem publicBatchWrapper86_f9164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 7) = a (.wire 50 75) * a (.virt 10117) := by
  have c29886 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29887 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29888 := (publicBatchWrapper86_copies934 a h).1
  have e_476_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_1
  simp only [← c29886, ← c29887, ← c29888] at e_476_1
  have hr := e_476_1
  linear_combination hr

theorem publicBatchWrapper86_f9165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 11) = a (.wire 50 75) * a (.virt 10118) := by
  have c29889 := (publicBatchWrapper86_copies934 a h).2.1
  have c29890 := (publicBatchWrapper86_copies934 a h).2.2.1
  have c29891 := (publicBatchWrapper86_copies934 a h).2.2.2.1
  have e_476_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_2
  simp only [← c29889, ← c29890, ← c29891] at e_476_2
  have hr := e_476_2
  linear_combination hr

theorem publicBatchWrapper86_f9166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 15) = a (.wire 50 75) * a (.virt 10119) := by
  have c29892 := (publicBatchWrapper86_copies934 a h).2.2.2.2.1
  have c29893 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.1
  have c29894 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.1
  have e_476_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_3
  simp only [← c29892, ← c29893, ← c29894] at e_476_3
  have hr := e_476_3
  linear_combination hr

theorem publicBatchWrapper86_f9167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 19) = a (.wire 50 75) * a (.virt 10121) := by
  have c29895 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.1
  have c29896 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.1
  have c29897 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.1
  have e_476_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_4
  simp only [← c29895, ← c29896, ← c29897] at e_476_4
  have hr := e_476_4
  linear_combination hr

theorem publicBatchWrapper86_f9168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 23) = a (.wire 50 75) * a (.virt 10122) := by
  have c29898 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29899 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29900 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_5
  simp only [← c29898, ← c29899, ← c29900] at e_476_5
  have hr := e_476_5
  linear_combination hr

theorem publicBatchWrapper86_f9169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 27) = a (.wire 50 75) * a (.virt 10123) := by
  have c29901 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29902 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29903 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_6
  simp only [← c29901, ← c29902, ← c29903] at e_476_6
  have hr := e_476_6
  linear_combination hr

theorem publicBatchWrapper86_f9170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 31) = a (.wire 50 75) * a (.virt 10124) := by
  have c29904 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29905 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29906 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_7
  simp only [← c29904, ← c29905, ← c29906] at e_476_7
  have hr := e_476_7
  linear_combination hr

theorem publicBatchWrapper86_f9171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 35) = a (.wire 50 75) * a (.virt 10126) := by
  have c29907 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29908 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29909 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_8
  simp only [← c29907, ← c29908, ← c29909] at e_476_8
  have hr := e_476_8
  linear_combination hr

theorem publicBatchWrapper86_f9172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 39) = a (.wire 50 75) * a (.virt 10127) := by
  have c29910 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29911 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29912 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_9
  simp only [← c29910, ← c29911, ← c29912] at e_476_9
  have hr := e_476_9
  linear_combination hr

theorem publicBatchWrapper86_f9173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 43) = a (.wire 50 75) * a (.virt 10128) := by
  have c29913 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29914 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29915 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_10
  simp only [← c29913, ← c29914, ← c29915] at e_476_10
  have hr := e_476_10
  linear_combination hr

theorem publicBatchWrapper86_f9174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 47) = a (.wire 50 75) * a (.virt 10129) := by
  have c29916 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29917 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29918 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_11
  simp only [← c29916, ← c29917, ← c29918] at e_476_11
  have hr := e_476_11
  linear_combination hr

theorem publicBatchWrapper86_f9175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 51) = a (.wire 50 75) * a (.virt 10131) := by
  have c29919 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29920 := (publicBatchWrapper86_copies935 a h).1
  have c29921 := (publicBatchWrapper86_copies935 a h).2.1
  have e_476_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_12
  simp only [← c29919, ← c29920, ← c29921] at e_476_12
  have hr := e_476_12
  linear_combination hr

theorem publicBatchWrapper86_f9176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 55) = a (.wire 50 75) * a (.virt 10132) := by
  have c29922 := (publicBatchWrapper86_copies935 a h).2.2.1
  have c29923 := (publicBatchWrapper86_copies935 a h).2.2.2.1
  have c29924 := (publicBatchWrapper86_copies935 a h).2.2.2.2.1
  have e_476_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_13
  simp only [← c29922, ← c29923, ← c29924] at e_476_13
  have hr := e_476_13
  linear_combination hr

theorem publicBatchWrapper86_f9177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 59) = a (.wire 50 75) * a (.virt 10133) := by
  have c29925 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.1
  have c29926 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.1
  have c29927 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.1
  have e_476_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_14
  simp only [← c29925, ← c29926, ← c29927] at e_476_14
  have hr := e_476_14
  linear_combination hr

theorem publicBatchWrapper86_f9178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 63) = a (.wire 50 75) * a (.virt 10134) := by
  have c29928 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.1
  have c29929 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.1
  have c29930 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_476_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_15
  simp only [← c29928, ← c29929, ← c29930] at e_476_15
  have hr := e_476_15
  linear_combination hr

theorem publicBatchWrapper86_f9179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 67) = a (.wire 50 75) * a (.virt 10136) := by
  have c29931 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29932 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29933 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_16
  simp only [← c29931, ← c29932, ← c29933] at e_476_16
  have hr := e_476_16
  linear_combination hr

theorem publicBatchWrapper86_f9180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 71) = a (.wire 50 75) * a (.virt 10137) := by
  have c29934 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29935 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29936 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_17
  simp only [← c29934, ← c29935, ← c29936] at e_476_17
  have hr := e_476_17
  linear_combination hr

theorem publicBatchWrapper86_f9181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 75) = a (.wire 50 75) * a (.virt 10138) := by
  have c29937 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29938 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29939 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_18
  simp only [← c29937, ← c29938, ← c29939] at e_476_18
  have hr := e_476_18
  linear_combination hr

theorem publicBatchWrapper86_f9182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 79) = a (.wire 50 75) * a (.virt 10139) := by
  have c29940 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29941 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29942 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_19
  simp only [← c29940, ← c29941, ← c29942] at e_476_19
  have hr := e_476_19
  linear_combination hr

theorem publicBatchWrapper86_f9183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 3) = a (.wire 50 75) * a (.virt 10141) := by
  have c29943 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29944 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29945 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_0
  simp only [← c29943, ← c29944, ← c29945] at e_477_0
  have hr := e_477_0
  linear_combination hr

theorem publicBatchWrapper86_f9184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 7) = a (.wire 50 75) * a (.virt 10142) := by
  have c29946 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29947 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29948 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_1
  simp only [← c29946, ← c29947, ← c29948] at e_477_1
  have hr := e_477_1
  linear_combination hr

theorem publicBatchWrapper86_f9185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 11) = a (.wire 50 75) * a (.virt 10143) := by
  have c29949 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29950 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29951 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_477_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_2
  simp only [← c29949, ← c29950, ← c29951] at e_477_2
  have hr := e_477_2
  linear_combination hr

theorem publicBatchWrapper86_f9186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 15) = a (.wire 50 75) * a (.virt 10144) := by
  have c29952 := (publicBatchWrapper86_copies936 a h).1
  have c29953 := (publicBatchWrapper86_copies936 a h).2.1
  have c29954 := (publicBatchWrapper86_copies936 a h).2.2.1
  have e_477_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_3
  simp only [← c29952, ← c29953, ← c29954] at e_477_3
  have hr := e_477_3
  linear_combination hr

theorem publicBatchWrapper86_f9187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 19) = a (.wire 50 75) * a (.virt 10146) := by
  have c29955 := (publicBatchWrapper86_copies936 a h).2.2.2.1
  have c29956 := (publicBatchWrapper86_copies936 a h).2.2.2.2.1
  have c29957 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.1
  have e_477_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_4
  simp only [← c29955, ← c29956, ← c29957] at e_477_4
  have hr := e_477_4
  linear_combination hr

theorem publicBatchWrapper86_f9188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 23) = a (.wire 50 75) * a (.virt 10147) := by
  have c29958 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.1
  have c29959 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.1
  have c29960 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.1
  have e_477_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_5
  simp only [← c29958, ← c29959, ← c29960] at e_477_5
  have hr := e_477_5
  linear_combination hr

theorem publicBatchWrapper86_f9189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 27) = a (.wire 50 75) * a (.virt 10148) := by
  have c29961 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.1
  have c29962 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29963 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_6
  simp only [← c29961, ← c29962, ← c29963] at e_477_6
  have hr := e_477_6
  linear_combination hr

theorem publicBatchWrapper86_f9190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 31) = a (.wire 50 75) * a (.virt 10149) := by
  have c29964 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29965 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29966 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_7
  simp only [← c29964, ← c29965, ← c29966] at e_477_7
  have hr := e_477_7
  linear_combination hr

theorem publicBatchWrapper86_f9191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 35) = a (.wire 50 75) * a (.virt 10151) := by
  have c29967 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29968 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29969 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_8
  simp only [← c29967, ← c29968, ← c29969] at e_477_8
  have hr := e_477_8
  linear_combination hr

theorem publicBatchWrapper86_f9192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 39) = a (.wire 50 75) * a (.virt 10152) := by
  have c29970 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29971 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29972 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_9
  simp only [← c29970, ← c29971, ← c29972] at e_477_9
  have hr := e_477_9
  linear_combination hr

theorem publicBatchWrapper86_f9193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 43) = a (.wire 50 75) * a (.virt 10153) := by
  have c29973 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29974 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29975 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_10
  simp only [← c29973, ← c29974, ← c29975] at e_477_10
  have hr := e_477_10
  linear_combination hr

theorem publicBatchWrapper86_f9194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 47) = a (.wire 50 75) * a (.virt 10154) := by
  have c29976 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29977 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29978 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_11
  simp only [← c29976, ← c29977, ← c29978] at e_477_11
  have hr := e_477_11
  linear_combination hr

theorem publicBatchWrapper86_f9195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 51) = a (.wire 50 75) * a (.virt 10156) := by
  have c29979 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29980 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29981 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_12
  simp only [← c29979, ← c29980, ← c29981] at e_477_12
  have hr := e_477_12
  linear_combination hr

theorem publicBatchWrapper86_f9196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 55) = a (.wire 50 75) * a (.virt 10157) := by
  have c29982 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29983 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29984 := (publicBatchWrapper86_copies937 a h).1
  have e_477_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_13
  simp only [← c29982, ← c29983, ← c29984] at e_477_13
  have hr := e_477_13
  linear_combination hr

theorem publicBatchWrapper86_f9197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 59) = a (.wire 50 75) * a (.virt 10158) := by
  have c29985 := (publicBatchWrapper86_copies937 a h).2.1
  have c29986 := (publicBatchWrapper86_copies937 a h).2.2.1
  have c29987 := (publicBatchWrapper86_copies937 a h).2.2.2.1
  have e_477_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_14
  simp only [← c29985, ← c29986, ← c29987] at e_477_14
  have hr := e_477_14
  linear_combination hr

theorem publicBatchWrapper86_f9198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 63) = a (.wire 50 75) * a (.virt 10159) := by
  have c29988 := (publicBatchWrapper86_copies937 a h).2.2.2.2.1
  have c29989 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.1
  have c29990 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.1
  have e_477_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_15
  simp only [← c29988, ← c29989, ← c29990] at e_477_15
  have hr := e_477_15
  linear_combination hr

theorem publicBatchWrapper86_f9199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 67) = a (.wire 50 75) * a (.virt 10161) := by
  have c29991 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.1
  have c29992 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.1
  have c29993 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.1
  have e_477_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_16
  simp only [← c29991, ← c29992, ← c29993] at e_477_16
  have hr := e_477_16
  linear_combination hr

theorem publicBatchWrapper86_f9200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 71) = a (.wire 50 75) * a (.virt 10162) := by
  have c29994 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29995 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29996 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_17
  simp only [← c29994, ← c29995, ← c29996] at e_477_17
  have hr := e_477_17
  linear_combination hr

theorem publicBatchWrapper86_f9201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 75) = a (.wire 50 75) * a (.virt 10163) := by
  have c29997 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29998 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29999 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_18
  simp only [← c29997, ← c29998, ← c29999] at e_477_18
  have hr := e_477_18
  linear_combination hr

theorem publicBatchWrapper86_f9202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 79) = a (.wire 50 75) * a (.virt 10164) := by
  have c30000 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30001 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30002 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_19
  simp only [← c30000, ← c30001, ← c30002] at e_477_19
  have hr := e_477_19
  linear_combination hr

theorem publicBatchWrapper86_f9203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 3) = a (.wire 50 75) * a (.virt 10166) := by
  have c30003 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30004 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30005 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_0
  simp only [← c30003, ← c30004, ← c30005] at e_478_0
  have hr := e_478_0
  linear_combination hr

theorem publicBatchWrapper86_f9204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 7) = a (.wire 50 75) * a (.virt 10167) := by
  have c30006 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30007 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30008 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_1
  simp only [← c30006, ← c30007, ← c30008] at e_478_1
  have hr := e_478_1
  linear_combination hr

theorem publicBatchWrapper86_f9205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 11) = a (.wire 50 75) * a (.virt 10168) := by
  have c30009 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30010 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30011 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_2
  simp only [← c30009, ← c30010, ← c30011] at e_478_2
  have hr := e_478_2
  linear_combination hr

theorem publicBatchWrapper86_f9206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 15) = a (.wire 50 75) * a (.virt 10169) := by
  have c30012 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30013 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30014 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_3
  simp only [← c30012, ← c30013, ← c30014] at e_478_3
  have hr := e_478_3
  linear_combination hr

theorem publicBatchWrapper86_f9207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 19) = a (.wire 52 31) * a (.virt 10211) := by
  have c30015 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30016 := (publicBatchWrapper86_copies938 a h).1
  have c30017 := (publicBatchWrapper86_copies938 a h).2.1
  have e_478_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_4
  simp only [← c30015, ← c30016, ← c30017] at e_478_4
  have hr := e_478_4
  linear_combination hr

theorem publicBatchWrapper86_f9208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 23) = a (.wire 52 31) * a (.virt 10212) := by
  have c30018 := (publicBatchWrapper86_copies938 a h).2.2.1
  have c30019 := (publicBatchWrapper86_copies938 a h).2.2.2.1
  have c30020 := (publicBatchWrapper86_copies938 a h).2.2.2.2.1
  have e_478_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_5
  simp only [← c30018, ← c30019, ← c30020] at e_478_5
  have hr := e_478_5
  linear_combination hr

theorem publicBatchWrapper86_f9209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 27) = a (.wire 52 31) * a (.virt 10213) := by
  have c30021 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.1
  have c30022 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.1
  have c30023 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.1
  have e_478_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_6
  simp only [← c30021, ← c30022, ← c30023] at e_478_6
  have hr := e_478_6
  linear_combination hr

theorem publicBatchWrapper86_f9210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 31) = a (.wire 52 31) * a (.virt 10214) := by
  have c30024 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.1
  have c30025 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.1
  have c30026 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_478_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_7
  simp only [← c30024, ← c30025, ← c30026] at e_478_7
  have hr := e_478_7
  linear_combination hr

theorem publicBatchWrapper86_f9211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 35) = a (.wire 52 31) * a (.virt 10216) := by
  have c30027 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30028 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30029 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_8
  simp only [← c30027, ← c30028, ← c30029] at e_478_8
  have hr := e_478_8
  linear_combination hr

theorem publicBatchWrapper86_f9212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 39) = a (.wire 52 31) * a (.virt 10217) := by
  have c30030 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30031 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30032 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_9
  simp only [← c30030, ← c30031, ← c30032] at e_478_9
  have hr := e_478_9
  linear_combination hr

theorem publicBatchWrapper86_f9213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 43) = a (.wire 52 31) * a (.virt 10218) := by
  have c30033 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30034 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30035 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_10
  simp only [← c30033, ← c30034, ← c30035] at e_478_10
  have hr := e_478_10
  linear_combination hr

theorem publicBatchWrapper86_f9214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 47) = a (.wire 52 31) * a (.virt 10219) := by
  have c30036 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30037 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30038 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_11
  simp only [← c30036, ← c30037, ← c30038] at e_478_11
  have hr := e_478_11
  linear_combination hr

theorem publicBatchWrapper86_f9215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 51) = a (.wire 52 31) * a (.virt 10221) := by
  have c30039 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30040 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30041 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_12
  simp only [← c30039, ← c30040, ← c30041] at e_478_12
  have hr := e_478_12
  linear_combination hr

theorem publicBatchWrapper86_f9216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 55) = a (.wire 52 31) * a (.virt 10222) := by
  have c30042 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30043 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30044 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_13
  simp only [← c30042, ← c30043, ← c30044] at e_478_13
  have hr := e_478_13
  linear_combination hr

theorem publicBatchWrapper86_f9217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 59) = a (.wire 52 31) * a (.virt 10223) := by
  have c30045 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30046 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30047 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_478_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_14
  simp only [← c30045, ← c30046, ← c30047] at e_478_14
  have hr := e_478_14
  linear_combination hr

theorem publicBatchWrapper86_f9218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 63) = a (.wire 52 31) * a (.virt 10224) := by
  have c30048 := (publicBatchWrapper86_copies939 a h).1
  have c30049 := (publicBatchWrapper86_copies939 a h).2.1
  have c30050 := (publicBatchWrapper86_copies939 a h).2.2.1
  have e_478_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_15
  simp only [← c30048, ← c30049, ← c30050] at e_478_15
  have hr := e_478_15
  linear_combination hr

theorem publicBatchWrapper86_f9219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 67) = a (.wire 52 31) * a (.virt 10226) := by
  have c30051 := (publicBatchWrapper86_copies939 a h).2.2.2.1
  have c30052 := (publicBatchWrapper86_copies939 a h).2.2.2.2.1
  have c30053 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.1
  have e_478_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_16
  simp only [← c30051, ← c30052, ← c30053] at e_478_16
  have hr := e_478_16
  linear_combination hr

theorem publicBatchWrapper86_f9220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 71) = a (.wire 52 31) * a (.virt 10227) := by
  have c30054 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.1
  have c30055 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.1
  have c30056 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.1
  have e_478_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_17
  simp only [← c30054, ← c30055, ← c30056] at e_478_17
  have hr := e_478_17
  linear_combination hr

theorem publicBatchWrapper86_f9221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 75) = a (.wire 52 31) * a (.virt 10228) := by
  have c30057 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.1
  have c30058 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30059 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_18
  simp only [← c30057, ← c30058, ← c30059] at e_478_18
  have hr := e_478_18
  linear_combination hr

theorem publicBatchWrapper86_f9222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 79) = a (.wire 52 31) * a (.virt 10229) := by
  have c30060 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30061 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30062 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_19
  simp only [← c30060, ← c30061, ← c30062] at e_478_19
  have hr := e_478_19
  linear_combination hr

theorem publicBatchWrapper86_f9223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 3) = a (.wire 52 31) * a (.virt 10231) := by
  have c30063 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30064 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30065 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_0
  simp only [← c30063, ← c30064, ← c30065] at e_479_0
  have hr := e_479_0
  linear_combination hr

theorem publicBatchWrapper86_f9224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 7) = a (.wire 52 31) * a (.virt 10232) := by
  have c30066 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30067 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30068 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_1
  simp only [← c30066, ← c30067, ← c30068] at e_479_1
  have hr := e_479_1
  linear_combination hr

theorem publicBatchWrapper86_f9225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 11) = a (.wire 52 31) * a (.virt 10233) := by
  have c30069 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30070 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30071 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_2
  simp only [← c30069, ← c30070, ← c30071] at e_479_2
  have hr := e_479_2
  linear_combination hr

theorem publicBatchWrapper86_f9226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 15) = a (.wire 52 31) * a (.virt 10234) := by
  have c30072 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30073 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30074 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_3
  simp only [← c30072, ← c30073, ← c30074] at e_479_3
  have hr := e_479_3
  linear_combination hr

theorem publicBatchWrapper86_f9227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 19) = a (.wire 52 31) * a (.virt 10236) := by
  have c30075 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30076 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30077 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_4
  simp only [← c30075, ← c30076, ← c30077] at e_479_4
  have hr := e_479_4
  linear_combination hr

theorem publicBatchWrapper86_f9228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 23) = a (.wire 52 31) * a (.virt 10237) := by
  have c30078 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30079 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30080 := (publicBatchWrapper86_copies940 a h).1
  have e_479_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_5
  simp only [← c30078, ← c30079, ← c30080] at e_479_5
  have hr := e_479_5
  linear_combination hr

theorem publicBatchWrapper86_f9229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 27) = a (.wire 52 31) * a (.virt 10238) := by
  have c30081 := (publicBatchWrapper86_copies940 a h).2.1
  have c30082 := (publicBatchWrapper86_copies940 a h).2.2.1
  have c30083 := (publicBatchWrapper86_copies940 a h).2.2.2.1
  have e_479_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_6
  simp only [← c30081, ← c30082, ← c30083] at e_479_6
  have hr := e_479_6
  linear_combination hr

theorem publicBatchWrapper86_f9230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 31) = a (.wire 52 31) * a (.virt 10239) := by
  have c30084 := (publicBatchWrapper86_copies940 a h).2.2.2.2.1
  have c30085 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.1
  have c30086 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.1
  have e_479_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_7
  simp only [← c30084, ← c30085, ← c30086] at e_479_7
  have hr := e_479_7
  linear_combination hr

theorem publicBatchWrapper86_f9231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 35) = a (.wire 52 31) * a (.virt 10241) := by
  have c30087 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.1
  have c30088 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.1
  have c30089 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.1
  have e_479_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_8
  simp only [← c30087, ← c30088, ← c30089] at e_479_8
  have hr := e_479_8
  linear_combination hr

theorem publicBatchWrapper86_f9232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 39) = a (.wire 52 31) * a (.virt 10242) := by
  have c30090 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30091 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30092 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_9
  simp only [← c30090, ← c30091, ← c30092] at e_479_9
  have hr := e_479_9
  linear_combination hr

theorem publicBatchWrapper86_f9233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 43) = a (.wire 52 31) * a (.virt 10243) := by
  have c30093 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30094 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30095 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_10
  simp only [← c30093, ← c30094, ← c30095] at e_479_10
  have hr := e_479_10
  linear_combination hr

theorem publicBatchWrapper86_f9234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 47) = a (.wire 52 31) * a (.virt 10244) := by
  have c30096 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30097 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30098 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_11
  simp only [← c30096, ← c30097, ← c30098] at e_479_11
  have hr := e_479_11
  linear_combination hr

theorem publicBatchWrapper86_f9235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 51) = a (.wire 52 31) * a (.virt 10246) := by
  have c30099 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30100 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30101 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_12
  simp only [← c30099, ← c30100, ← c30101] at e_479_12
  have hr := e_479_12
  linear_combination hr

theorem publicBatchWrapper86_f9236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 55) = a (.wire 52 31) * a (.virt 10247) := by
  have c30102 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30103 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30104 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_13
  simp only [← c30102, ← c30103, ← c30104] at e_479_13
  have hr := e_479_13
  linear_combination hr

theorem publicBatchWrapper86_f9237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 59) = a (.wire 52 31) * a (.virt 10248) := by
  have c30105 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30106 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30107 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_14
  simp only [← c30105, ← c30106, ← c30107] at e_479_14
  have hr := e_479_14
  linear_combination hr

theorem publicBatchWrapper86_f9238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 63) = a (.wire 52 31) * a (.virt 10249) := by
  have c30108 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30109 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30110 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_15
  simp only [← c30108, ← c30109, ← c30110] at e_479_15
  have hr := e_479_15
  linear_combination hr

theorem publicBatchWrapper86_f9239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 67) = a (.wire 52 31) * a (.virt 10251) := by
  have c30111 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30112 := (publicBatchWrapper86_copies941 a h).1
  have c30113 := (publicBatchWrapper86_copies941 a h).2.1
  have e_479_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_16
  simp only [← c30111, ← c30112, ← c30113] at e_479_16
  have hr := e_479_16
  linear_combination hr

theorem publicBatchWrapper86_f9240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 71) = a (.wire 52 31) * a (.virt 10252) := by
  have c30114 := (publicBatchWrapper86_copies941 a h).2.2.1
  have c30115 := (publicBatchWrapper86_copies941 a h).2.2.2.1
  have c30116 := (publicBatchWrapper86_copies941 a h).2.2.2.2.1
  have e_479_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_17
  simp only [← c30114, ← c30115, ← c30116] at e_479_17
  have hr := e_479_17
  linear_combination hr

theorem publicBatchWrapper86_f9241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 75) = a (.wire 52 31) * a (.virt 10253) := by
  have c30117 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.1
  have c30118 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.1
  have c30119 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.1
  have e_479_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_18
  simp only [← c30117, ← c30118, ← c30119] at e_479_18
  have hr := e_479_18
  linear_combination hr

theorem publicBatchWrapper86_f9242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 79) = a (.wire 52 31) * a (.virt 10254) := by
  have c30120 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.1
  have c30121 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.1
  have c30122 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_479_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_19
  simp only [← c30120, ← c30121, ← c30122] at e_479_19
  have hr := e_479_19
  linear_combination hr

theorem publicBatchWrapper86_f9243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 3) = a (.wire 52 31) * a (.virt 10256) := by
  have c30123 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30124 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30125 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_0
  simp only [← c30123, ← c30124, ← c30125] at e_480_0
  have hr := e_480_0
  linear_combination hr

theorem publicBatchWrapper86_f9244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 7) = a (.wire 52 31) * a (.virt 10257) := by
  have c30126 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30127 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30128 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_1
  simp only [← c30126, ← c30127, ← c30128] at e_480_1
  have hr := e_480_1
  linear_combination hr

theorem publicBatchWrapper86_f9245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 11) = a (.wire 52 31) * a (.virt 10258) := by
  have c30129 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30130 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30131 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_2
  simp only [← c30129, ← c30130, ← c30131] at e_480_2
  have hr := e_480_2
  linear_combination hr

theorem publicBatchWrapper86_f9246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 15) = a (.wire 52 31) * a (.virt 10259) := by
  have c30132 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30133 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30134 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_3
  simp only [← c30132, ← c30133, ← c30134] at e_480_3
  have hr := e_480_3
  linear_combination hr

theorem publicBatchWrapper86_f9247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 19) = a (.wire 52 31) * a (.virt 10261) := by
  have c30135 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30136 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30137 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_4
  simp only [← c30135, ← c30136, ← c30137] at e_480_4
  have hr := e_480_4
  linear_combination hr

theorem publicBatchWrapper86_f9248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 23) = a (.wire 52 31) * a (.virt 10262) := by
  have c30138 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30139 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30140 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_5
  simp only [← c30138, ← c30139, ← c30140] at e_480_5
  have hr := e_480_5
  linear_combination hr

theorem publicBatchWrapper86_f9249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 27) = a (.wire 52 31) * a (.virt 10263) := by
  have c30141 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30142 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30143 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_480_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_6
  simp only [← c30141, ← c30142, ← c30143] at e_480_6
  have hr := e_480_6
  linear_combination hr

theorem publicBatchWrapper86_f9250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 31) = a (.wire 52 31) * a (.virt 10264) := by
  have c30144 := (publicBatchWrapper86_copies942 a h).1
  have c30145 := (publicBatchWrapper86_copies942 a h).2.1
  have c30146 := (publicBatchWrapper86_copies942 a h).2.2.1
  have e_480_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_7
  simp only [← c30144, ← c30145, ← c30146] at e_480_7
  have hr := e_480_7
  linear_combination hr

theorem publicBatchWrapper86_f9251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 35) = a (.wire 52 31) * a (.virt 10266) := by
  have c30147 := (publicBatchWrapper86_copies942 a h).2.2.2.1
  have c30148 := (publicBatchWrapper86_copies942 a h).2.2.2.2.1
  have c30149 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.1
  have e_480_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_8
  simp only [← c30147, ← c30148, ← c30149] at e_480_8
  have hr := e_480_8
  linear_combination hr

theorem publicBatchWrapper86_f9252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 39) = a (.wire 52 31) * a (.virt 10267) := by
  have c30150 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.1
  have c30151 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.1
  have c30152 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.1
  have e_480_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_9
  simp only [← c30150, ← c30151, ← c30152] at e_480_9
  have hr := e_480_9
  linear_combination hr

theorem publicBatchWrapper86_f9253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 43) = a (.wire 52 31) * a (.virt 10268) := by
  have c30153 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.1
  have c30154 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30155 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_10
  simp only [← c30153, ← c30154, ← c30155] at e_480_10
  have hr := e_480_10
  linear_combination hr

theorem publicBatchWrapper86_f9254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 47) = a (.wire 52 31) * a (.virt 10269) := by
  have c30156 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30157 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30158 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_11
  simp only [← c30156, ← c30157, ← c30158] at e_480_11
  have hr := e_480_11
  linear_combination hr

theorem publicBatchWrapper86_f9255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 51) = a (.wire 52 31) * a (.virt 10271) := by
  have c30159 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30160 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30161 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_12
  simp only [← c30159, ← c30160, ← c30161] at e_480_12
  have hr := e_480_12
  linear_combination hr

theorem publicBatchWrapper86_f9256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 55) = a (.wire 52 31) * a (.virt 10272) := by
  have c30162 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30163 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30164 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_13
  simp only [← c30162, ← c30163, ← c30164] at e_480_13
  have hr := e_480_13
  linear_combination hr

theorem publicBatchWrapper86_f9257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 59) = a (.wire 52 31) * a (.virt 10273) := by
  have c30165 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30166 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30167 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_14
  simp only [← c30165, ← c30166, ← c30167] at e_480_14
  have hr := e_480_14
  linear_combination hr

theorem publicBatchWrapper86_f9258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 63) = a (.wire 52 31) * a (.virt 10274) := by
  have c30168 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30169 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30170 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_15
  simp only [← c30168, ← c30169, ← c30170] at e_480_15
  have hr := e_480_15
  linear_combination hr

theorem publicBatchWrapper86_f9259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 67) = a (.wire 52 31) * a (.virt 10276) := by
  have c30171 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30172 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30173 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_16
  simp only [← c30171, ← c30172, ← c30173] at e_480_16
  have hr := e_480_16
  linear_combination hr

theorem publicBatchWrapper86_f9260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 71) = a (.wire 52 31) * a (.virt 10277) := by
  have c30174 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30175 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30176 := (publicBatchWrapper86_copies943 a h).1
  have e_480_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_17
  simp only [← c30174, ← c30175, ← c30176] at e_480_17
  have hr := e_480_17
  linear_combination hr

theorem publicBatchWrapper86_f9261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 75) = a (.wire 52 31) * a (.virt 10278) := by
  have c30177 := (publicBatchWrapper86_copies943 a h).2.1
  have c30178 := (publicBatchWrapper86_copies943 a h).2.2.1
  have c30179 := (publicBatchWrapper86_copies943 a h).2.2.2.1
  have e_480_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_18
  simp only [← c30177, ← c30178, ← c30179] at e_480_18
  have hr := e_480_18
  linear_combination hr

theorem publicBatchWrapper86_f9262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 79) = a (.wire 52 31) * a (.virt 10279) := by
  have c30180 := (publicBatchWrapper86_copies943 a h).2.2.2.2.1
  have c30181 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.1
  have c30182 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.1
  have e_480_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_19
  simp only [← c30180, ← c30181, ← c30182] at e_480_19
  have hr := e_480_19
  linear_combination hr

theorem publicBatchWrapper86_f9263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 3) = a (.wire 52 31) * a (.virt 10281) := by
  have c30183 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.1
  have c30184 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.1
  have c30185 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.1
  have e_481_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_0
  simp only [← c30183, ← c30184, ← c30185] at e_481_0
  have hr := e_481_0
  linear_combination hr

theorem publicBatchWrapper86_f9264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 7) = a (.wire 52 31) * a (.virt 10282) := by
  have c30186 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30187 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30188 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_1
  simp only [← c30186, ← c30187, ← c30188] at e_481_1
  have hr := e_481_1
  linear_combination hr

theorem publicBatchWrapper86_f9265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 11) = a (.wire 52 31) * a (.virt 10283) := by
  have c30189 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30190 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30191 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_2
  simp only [← c30189, ← c30190, ← c30191] at e_481_2
  have hr := e_481_2
  linear_combination hr

theorem publicBatchWrapper86_f9266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 15) = a (.wire 52 31) * a (.virt 10284) := by
  have c30192 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30193 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30194 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_3
  simp only [← c30192, ← c30193, ← c30194] at e_481_3
  have hr := e_481_3
  linear_combination hr

theorem publicBatchWrapper86_f9267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 19) = a (.wire 52 31) * a (.virt 10286) := by
  have c30195 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30196 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30197 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_4
  simp only [← c30195, ← c30196, ← c30197] at e_481_4
  have hr := e_481_4
  linear_combination hr

theorem publicBatchWrapper86_f9268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 23) = a (.wire 52 31) * a (.virt 10287) := by
  have c30198 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30199 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30200 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_5
  simp only [← c30198, ← c30199, ← c30200] at e_481_5
  have hr := e_481_5
  linear_combination hr

theorem publicBatchWrapper86_f9269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 27) = a (.wire 52 31) * a (.virt 10288) := by
  have c30201 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30202 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30203 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_6
  simp only [← c30201, ← c30202, ← c30203] at e_481_6
  have hr := e_481_6
  linear_combination hr

theorem publicBatchWrapper86_f9270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 31) = a (.wire 52 31) * a (.virt 10289) := by
  have c30204 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30205 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30206 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_7
  simp only [← c30204, ← c30205, ← c30206] at e_481_7
  have hr := e_481_7
  linear_combination hr

theorem publicBatchWrapper86_f9271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 35) = a (.wire 52 31) * a (.virt 10291) := by
  have c30207 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30208 := (publicBatchWrapper86_copies944 a h).1
  have c30209 := (publicBatchWrapper86_copies944 a h).2.1
  have e_481_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_8
  simp only [← c30207, ← c30208, ← c30209] at e_481_8
  have hr := e_481_8
  linear_combination hr

theorem publicBatchWrapper86_f9272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 39) = a (.wire 52 31) * a (.virt 10292) := by
  have c30210 := (publicBatchWrapper86_copies944 a h).2.2.1
  have c30211 := (publicBatchWrapper86_copies944 a h).2.2.2.1
  have c30212 := (publicBatchWrapper86_copies944 a h).2.2.2.2.1
  have e_481_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_9
  simp only [← c30210, ← c30211, ← c30212] at e_481_9
  have hr := e_481_9
  linear_combination hr

theorem publicBatchWrapper86_f9273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 43) = a (.wire 52 31) * a (.virt 10293) := by
  have c30213 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.1
  have c30214 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.1
  have c30215 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.1
  have e_481_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_10
  simp only [← c30213, ← c30214, ← c30215] at e_481_10
  have hr := e_481_10
  linear_combination hr

theorem publicBatchWrapper86_f9274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 47) = a (.wire 52 31) * a (.virt 10294) := by
  have c30216 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.1
  have c30217 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.1
  have c30218 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_481_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_11
  simp only [← c30216, ← c30217, ← c30218] at e_481_11
  have hr := e_481_11
  linear_combination hr

theorem publicBatchWrapper86_f9275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 51) = a (.wire 52 31) * a (.virt 10296) := by
  have c30219 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30220 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30221 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_12
  simp only [← c30219, ← c30220, ← c30221] at e_481_12
  have hr := e_481_12
  linear_combination hr

theorem publicBatchWrapper86_f9276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 55) = a (.wire 52 31) * a (.virt 10297) := by
  have c30222 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30223 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30224 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_13
  simp only [← c30222, ← c30223, ← c30224] at e_481_13
  have hr := e_481_13
  linear_combination hr

theorem publicBatchWrapper86_f9277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 59) = a (.wire 52 31) * a (.virt 10298) := by
  have c30225 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30226 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30227 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_14
  simp only [← c30225, ← c30226, ← c30227] at e_481_14
  have hr := e_481_14
  linear_combination hr

theorem publicBatchWrapper86_f9278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 63) = a (.wire 52 31) * a (.virt 10299) := by
  have c30228 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30229 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30230 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_15
  simp only [← c30228, ← c30229, ← c30230] at e_481_15
  have hr := e_481_15
  linear_combination hr

theorem publicBatchWrapper86_f9279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 67) = a (.wire 52 31) * a (.virt 10301) := by
  have c30231 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30232 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30233 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_16
  simp only [← c30231, ← c30232, ← c30233] at e_481_16
  have hr := e_481_16
  linear_combination hr

theorem publicBatchWrapper86_f9280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 71) = a (.wire 52 31) * a (.virt 10302) := by
  have c30234 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30235 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30236 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_17
  simp only [← c30234, ← c30235, ← c30236] at e_481_17
  have hr := e_481_17
  linear_combination hr

theorem publicBatchWrapper86_f9281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 75) = a (.wire 52 31) * a (.virt 10303) := by
  have c30237 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30238 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30239 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_481_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_18
  simp only [← c30237, ← c30238, ← c30239] at e_481_18
  have hr := e_481_18
  linear_combination hr

theorem publicBatchWrapper86_f9282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 79) = a (.wire 52 31) * a (.virt 10304) := by
  have c30240 := (publicBatchWrapper86_copies945 a h).1
  have c30241 := (publicBatchWrapper86_copies945 a h).2.1
  have c30242 := (publicBatchWrapper86_copies945 a h).2.2.1
  have e_481_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_19
  simp only [← c30240, ← c30241, ← c30242] at e_481_19
  have hr := e_481_19
  linear_combination hr

theorem publicBatchWrapper86_f9283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 3) = a (.wire 52 31) * a (.virt 10306) := by
  have c30243 := (publicBatchWrapper86_copies945 a h).2.2.2.1
  have c30244 := (publicBatchWrapper86_copies945 a h).2.2.2.2.1
  have c30245 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.1
  have e_482_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_0
  simp only [← c30243, ← c30244, ← c30245] at e_482_0
  have hr := e_482_0
  linear_combination hr

theorem publicBatchWrapper86_f9284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 7) = a (.wire 52 31) * a (.virt 10307) := by
  have c30246 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.1
  have c30247 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.1
  have c30248 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.1
  have e_482_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_1
  simp only [← c30246, ← c30247, ← c30248] at e_482_1
  have hr := e_482_1
  linear_combination hr

theorem publicBatchWrapper86_f9285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 11) = a (.wire 52 31) * a (.virt 10308) := by
  have c30249 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.1
  have c30250 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30251 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_2
  simp only [← c30249, ← c30250, ← c30251] at e_482_2
  have hr := e_482_2
  linear_combination hr

theorem publicBatchWrapper86_f9286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 15) = a (.wire 52 31) * a (.virt 10309) := by
  have c30252 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30253 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30254 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_3
  simp only [← c30252, ← c30253, ← c30254] at e_482_3
  have hr := e_482_3
  linear_combination hr

theorem publicBatchWrapper86_f9287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 19) = a (.wire 52 31) * a (.virt 10311) := by
  have c30255 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30256 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30257 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_4
  simp only [← c30255, ← c30256, ← c30257] at e_482_4
  have hr := e_482_4
  linear_combination hr

theorem publicBatchWrapper86_f9288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 23) = a (.wire 52 31) * a (.virt 10312) := by
  have c30258 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30259 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30260 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_5
  simp only [← c30258, ← c30259, ← c30260] at e_482_5
  have hr := e_482_5
  linear_combination hr

theorem publicBatchWrapper86_f9289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 27) = a (.wire 52 31) * a (.virt 10313) := by
  have c30261 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30262 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30263 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_6
  simp only [← c30261, ← c30262, ← c30263] at e_482_6
  have hr := e_482_6
  linear_combination hr

theorem publicBatchWrapper86_f9290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 31) = a (.wire 52 31) * a (.virt 10314) := by
  have c30264 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30265 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30266 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_7
  simp only [← c30264, ← c30265, ← c30266] at e_482_7
  have hr := e_482_7
  linear_combination hr

theorem publicBatchWrapper86_f9291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 35) = a (.wire 52 31) * a (.virt 10316) := by
  have c30267 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30268 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30269 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_8
  simp only [← c30267, ← c30268, ← c30269] at e_482_8
  have hr := e_482_8
  linear_combination hr

theorem publicBatchWrapper86_f9292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 39) = a (.wire 52 31) * a (.virt 10317) := by
  have c30270 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30271 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30272 := (publicBatchWrapper86_copies946 a h).1
  have e_482_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_9
  simp only [← c30270, ← c30271, ← c30272] at e_482_9
  have hr := e_482_9
  linear_combination hr

theorem publicBatchWrapper86_f9293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 43) = a (.wire 52 31) * a (.virt 10318) := by
  have c30273 := (publicBatchWrapper86_copies946 a h).2.1
  have c30274 := (publicBatchWrapper86_copies946 a h).2.2.1
  have c30275 := (publicBatchWrapper86_copies946 a h).2.2.2.1
  have e_482_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_10
  simp only [← c30273, ← c30274, ← c30275] at e_482_10
  have hr := e_482_10
  linear_combination hr

theorem publicBatchWrapper86_f9294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 47) = a (.wire 52 31) * a (.virt 10319) := by
  have c30276 := (publicBatchWrapper86_copies946 a h).2.2.2.2.1
  have c30277 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.1
  have c30278 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.1
  have e_482_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_11
  simp only [← c30276, ← c30277, ← c30278] at e_482_11
  have hr := e_482_11
  linear_combination hr

theorem publicBatchWrapper86_f9295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 51) = a (.wire 52 31) * a (.virt 10321) := by
  have c30279 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.1
  have c30280 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.1
  have c30281 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.1
  have e_482_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_12
  simp only [← c30279, ← c30280, ← c30281] at e_482_12
  have hr := e_482_12
  linear_combination hr

theorem publicBatchWrapper86_f9296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 55) = a (.wire 52 31) * a (.virt 10322) := by
  have c30282 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30283 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30284 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_13
  simp only [← c30282, ← c30283, ← c30284] at e_482_13
  have hr := e_482_13
  linear_combination hr

theorem publicBatchWrapper86_f9297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 59) = a (.wire 52 31) * a (.virt 10323) := by
  have c30285 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30286 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30287 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_14
  simp only [← c30285, ← c30286, ← c30287] at e_482_14
  have hr := e_482_14
  linear_combination hr

theorem publicBatchWrapper86_f9298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 63) = a (.wire 52 31) * a (.virt 10324) := by
  have c30288 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30289 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30290 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_15
  simp only [← c30288, ← c30289, ← c30290] at e_482_15
  have hr := e_482_15
  linear_combination hr

theorem publicBatchWrapper86_f9299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 67) = a (.wire 52 31) * a (.virt 10326) := by
  have c30291 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30292 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30293 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_16
  simp only [← c30291, ← c30292, ← c30293] at e_482_16
  have hr := e_482_16
  linear_combination hr

theorem publicBatchWrapper86_f9300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 71) = a (.wire 52 31) * a (.virt 10327) := by
  have c30294 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30295 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30296 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_17
  simp only [← c30294, ← c30295, ← c30296] at e_482_17
  have hr := e_482_17
  linear_combination hr

theorem publicBatchWrapper86_f9301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 75) = a (.wire 52 31) * a (.virt 10328) := by
  have c30297 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30298 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30299 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_18
  simp only [← c30297, ← c30298, ← c30299] at e_482_18
  have hr := e_482_18
  linear_combination hr

theorem publicBatchWrapper86_f9302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 79) = a (.wire 52 31) * a (.virt 10329) := by
  have c30300 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30301 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30302 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_19
  simp only [← c30300, ← c30301, ← c30302] at e_482_19
  have hr := e_482_19
  linear_combination hr

theorem publicBatchWrapper86_f9303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 3) = a (.wire 52 31) * a (.virt 10331) := by
  have c30303 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30304 := (publicBatchWrapper86_copies947 a h).1
  have c30305 := (publicBatchWrapper86_copies947 a h).2.1
  have e_483_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_0
  simp only [← c30303, ← c30304, ← c30305] at e_483_0
  have hr := e_483_0
  linear_combination hr

theorem publicBatchWrapper86_f9304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 7) = a (.wire 52 31) * a (.virt 10332) := by
  have c30306 := (publicBatchWrapper86_copies947 a h).2.2.1
  have c30307 := (publicBatchWrapper86_copies947 a h).2.2.2.1
  have c30308 := (publicBatchWrapper86_copies947 a h).2.2.2.2.1
  have e_483_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_1
  simp only [← c30306, ← c30307, ← c30308] at e_483_1
  have hr := e_483_1
  linear_combination hr

theorem publicBatchWrapper86_f9305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 11) = a (.wire 52 31) * a (.virt 10333) := by
  have c30309 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.1
  have c30310 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.1
  have c30311 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.1
  have e_483_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_2
  simp only [← c30309, ← c30310, ← c30311] at e_483_2
  have hr := e_483_2
  linear_combination hr

theorem publicBatchWrapper86_f9306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 15) = a (.wire 52 31) * a (.virt 10334) := by
  have c30312 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.1
  have c30313 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.1
  have c30314 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_483_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_3
  simp only [← c30312, ← c30313, ← c30314] at e_483_3
  have hr := e_483_3
  linear_combination hr

theorem publicBatchWrapper86_f9307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 19) = a (.wire 52 31) * a (.virt 10336) := by
  have c30315 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30316 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30317 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_4
  simp only [← c30315, ← c30316, ← c30317] at e_483_4
  have hr := e_483_4
  linear_combination hr

theorem publicBatchWrapper86_f9308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 23) = a (.wire 52 31) * a (.virt 10337) := by
  have c30318 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30319 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30320 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_5
  simp only [← c30318, ← c30319, ← c30320] at e_483_5
  have hr := e_483_5
  linear_combination hr

theorem publicBatchWrapper86_f9309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 27) = a (.wire 52 31) * a (.virt 10338) := by
  have c30321 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30322 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30323 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_6
  simp only [← c30321, ← c30322, ← c30323] at e_483_6
  have hr := e_483_6
  linear_combination hr

theorem publicBatchWrapper86_f9310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 31) = a (.wire 52 31) * a (.virt 10339) := by
  have c30324 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30325 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30326 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_7
  simp only [← c30324, ← c30325, ← c30326] at e_483_7
  have hr := e_483_7
  linear_combination hr

theorem publicBatchWrapper86_f9311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 35) = a (.wire 52 31) * a (.virt 10341) := by
  have c30327 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30328 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30329 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_8
  simp only [← c30327, ← c30328, ← c30329] at e_483_8
  have hr := e_483_8
  linear_combination hr

theorem publicBatchWrapper86_f9312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 39) = a (.wire 52 31) * a (.virt 10342) := by
  have c30330 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30331 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30332 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_9
  simp only [← c30330, ← c30331, ← c30332] at e_483_9
  have hr := e_483_9
  linear_combination hr

theorem publicBatchWrapper86_f9313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 43) = a (.wire 52 31) * a (.virt 10343) := by
  have c30333 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30334 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30335 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_483_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_10
  simp only [← c30333, ← c30334, ← c30335] at e_483_10
  have hr := e_483_10
  linear_combination hr

theorem publicBatchWrapper86_f9314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 47) = a (.wire 52 31) * a (.virt 10344) := by
  have c30336 := (publicBatchWrapper86_copies948 a h).1
  have c30337 := (publicBatchWrapper86_copies948 a h).2.1
  have c30338 := (publicBatchWrapper86_copies948 a h).2.2.1
  have e_483_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_11
  simp only [← c30336, ← c30337, ← c30338] at e_483_11
  have hr := e_483_11
  linear_combination hr

theorem publicBatchWrapper86_f9315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 51) = a (.wire 52 31) * a (.virt 10346) := by
  have c30339 := (publicBatchWrapper86_copies948 a h).2.2.2.1
  have c30340 := (publicBatchWrapper86_copies948 a h).2.2.2.2.1
  have c30341 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.1
  have e_483_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_12
  simp only [← c30339, ← c30340, ← c30341] at e_483_12
  have hr := e_483_12
  linear_combination hr

theorem publicBatchWrapper86_f9316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 55) = a (.wire 52 31) * a (.virt 10347) := by
  have c30342 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.1
  have c30343 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.1
  have c30344 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.1
  have e_483_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_13
  simp only [← c30342, ← c30343, ← c30344] at e_483_13
  have hr := e_483_13
  linear_combination hr

theorem publicBatchWrapper86_f9317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 59) = a (.wire 52 31) * a (.virt 10348) := by
  have c30345 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.1
  have c30346 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30347 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_14
  simp only [← c30345, ← c30346, ← c30347] at e_483_14
  have hr := e_483_14
  linear_combination hr

theorem publicBatchWrapper86_f9318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 63) = a (.wire 52 31) * a (.virt 10349) := by
  have c30348 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30349 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30350 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_15
  simp only [← c30348, ← c30349, ← c30350] at e_483_15
  have hr := e_483_15
  linear_combination hr

theorem publicBatchWrapper86_f9319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 67) = a (.wire 52 31) * a (.virt 10351) := by
  have c30351 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30352 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30353 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_16
  simp only [← c30351, ← c30352, ← c30353] at e_483_16
  have hr := e_483_16
  linear_combination hr

theorem publicBatchWrapper86_f9320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 71) = a (.wire 52 31) * a (.virt 10352) := by
  have c30354 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30355 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30356 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_17
  simp only [← c30354, ← c30355, ← c30356] at e_483_17
  have hr := e_483_17
  linear_combination hr

theorem publicBatchWrapper86_f9321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 75) = a (.wire 52 31) * a (.virt 10353) := by
  have c30357 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30358 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30359 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_18
  simp only [← c30357, ← c30358, ← c30359] at e_483_18
  have hr := e_483_18
  linear_combination hr

theorem publicBatchWrapper86_f9322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 79) = a (.wire 52 31) * a (.virt 10354) := by
  have c30360 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30361 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30362 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_19
  simp only [← c30360, ← c30361, ← c30362] at e_483_19
  have hr := e_483_19
  linear_combination hr

theorem publicBatchWrapper86_f9323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 3) = a (.wire 52 31) * a (.virt 10356) := by
  have c30363 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30364 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30365 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_0
  simp only [← c30363, ← c30364, ← c30365] at e_484_0
  have hr := e_484_0
  linear_combination hr

theorem publicBatchWrapper86_f9324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 7) = a (.wire 52 31) * a (.virt 10357) := by
  have c30366 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30367 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30368 := (publicBatchWrapper86_copies949 a h).1
  have e_484_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_1
  simp only [← c30366, ← c30367, ← c30368] at e_484_1
  have hr := e_484_1
  linear_combination hr

theorem publicBatchWrapper86_f9325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 11) = a (.wire 52 31) * a (.virt 10358) := by
  have c30369 := (publicBatchWrapper86_copies949 a h).2.1
  have c30370 := (publicBatchWrapper86_copies949 a h).2.2.1
  have c30371 := (publicBatchWrapper86_copies949 a h).2.2.2.1
  have e_484_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_2
  simp only [← c30369, ← c30370, ← c30371] at e_484_2
  have hr := e_484_2
  linear_combination hr

theorem publicBatchWrapper86_f9326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 15) = a (.wire 52 31) * a (.virt 10359) := by
  have c30372 := (publicBatchWrapper86_copies949 a h).2.2.2.2.1
  have c30373 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.1
  have c30374 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.1
  have e_484_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_3
  simp only [← c30372, ← c30373, ← c30374] at e_484_3
  have hr := e_484_3
  linear_combination hr

theorem publicBatchWrapper86_f9327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 19) = a (.wire 52 31) * a (.virt 10361) := by
  have c30375 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.1
  have c30376 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.1
  have c30377 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.1
  have e_484_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_4
  simp only [← c30375, ← c30376, ← c30377] at e_484_4
  have hr := e_484_4
  linear_combination hr

theorem publicBatchWrapper86_f9328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 23) = a (.wire 52 31) * a (.virt 10362) := by
  have c30378 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30379 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30380 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_5
  simp only [← c30378, ← c30379, ← c30380] at e_484_5
  have hr := e_484_5
  linear_combination hr

theorem publicBatchWrapper86_f9329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 27) = a (.wire 52 31) * a (.virt 10363) := by
  have c30381 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30382 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30383 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_6
  simp only [← c30381, ← c30382, ← c30383] at e_484_6
  have hr := e_484_6
  linear_combination hr

theorem publicBatchWrapper86_f9330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 31) = a (.wire 52 31) * a (.virt 10364) := by
  have c30384 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30385 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30386 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_7
  simp only [← c30384, ← c30385, ← c30386] at e_484_7
  have hr := e_484_7
  linear_combination hr

theorem publicBatchWrapper86_f9331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 35) = a (.wire 52 31) * a (.virt 10366) := by
  have c30387 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30388 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30389 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_8
  simp only [← c30387, ← c30388, ← c30389] at e_484_8
  have hr := e_484_8
  linear_combination hr

theorem publicBatchWrapper86_f9332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 39) = a (.wire 52 31) * a (.virt 10367) := by
  have c30390 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30391 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30392 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_9
  simp only [← c30390, ← c30391, ← c30392] at e_484_9
  have hr := e_484_9
  linear_combination hr

theorem publicBatchWrapper86_f9333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 43) = a (.wire 52 31) * a (.virt 10368) := by
  have c30393 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30394 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30395 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_10
  simp only [← c30393, ← c30394, ← c30395] at e_484_10
  have hr := e_484_10
  linear_combination hr

theorem publicBatchWrapper86_f9334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 47) = a (.wire 52 31) * a (.virt 10369) := by
  have c30396 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30397 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30398 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_11
  simp only [← c30396, ← c30397, ← c30398] at e_484_11
  have hr := e_484_11
  linear_combination hr

theorem publicBatchWrapper86_f9335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 51) = a (.wire 52 67) * a (.virt 10411) := by
  have c30399 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30400 := (publicBatchWrapper86_copies950 a h).1
  have c30401 := (publicBatchWrapper86_copies950 a h).2.1
  have e_484_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_12
  simp only [← c30399, ← c30400, ← c30401] at e_484_12
  have hr := e_484_12
  linear_combination hr

theorem publicBatchWrapper86_f9336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 55) = a (.wire 52 67) * a (.virt 10412) := by
  have c30402 := (publicBatchWrapper86_copies950 a h).2.2.1
  have c30403 := (publicBatchWrapper86_copies950 a h).2.2.2.1
  have c30404 := (publicBatchWrapper86_copies950 a h).2.2.2.2.1
  have e_484_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_13
  simp only [← c30402, ← c30403, ← c30404] at e_484_13
  have hr := e_484_13
  linear_combination hr

theorem publicBatchWrapper86_f9337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 59) = a (.wire 52 67) * a (.virt 10413) := by
  have c30405 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.1
  have c30406 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.1
  have c30407 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.1
  have e_484_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_14
  simp only [← c30405, ← c30406, ← c30407] at e_484_14
  have hr := e_484_14
  linear_combination hr

theorem publicBatchWrapper86_f9338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 63) = a (.wire 52 67) * a (.virt 10414) := by
  have c30408 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.1
  have c30409 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.1
  have c30410 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_484_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_15
  simp only [← c30408, ← c30409, ← c30410] at e_484_15
  have hr := e_484_15
  linear_combination hr

theorem publicBatchWrapper86_f9339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 67) = a (.wire 52 67) * a (.virt 10416) := by
  have c30411 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30412 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30413 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_16
  simp only [← c30411, ← c30412, ← c30413] at e_484_16
  have hr := e_484_16
  linear_combination hr

theorem publicBatchWrapper86_f9340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 71) = a (.wire 52 67) * a (.virt 10417) := by
  have c30414 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30415 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30416 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_17
  simp only [← c30414, ← c30415, ← c30416] at e_484_17
  have hr := e_484_17
  linear_combination hr

theorem publicBatchWrapper86_f9341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 75) = a (.wire 52 67) * a (.virt 10418) := by
  have c30417 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30418 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30419 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_18
  simp only [← c30417, ← c30418, ← c30419] at e_484_18
  have hr := e_484_18
  linear_combination hr

theorem publicBatchWrapper86_f9342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 79) = a (.wire 52 67) * a (.virt 10419) := by
  have c30420 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30421 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30422 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_19
  simp only [← c30420, ← c30421, ← c30422] at e_484_19
  have hr := e_484_19
  linear_combination hr

theorem publicBatchWrapper86_f9343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 3) = a (.wire 52 67) * a (.virt 10421) := by
  have c30423 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30424 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30425 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_0
  simp only [← c30423, ← c30424, ← c30425] at e_485_0
  have hr := e_485_0
  linear_combination hr

theorem publicBatchWrapper86_f9344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 7) = a (.wire 52 67) * a (.virt 10422) := by
  have c30426 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30427 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30428 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_1
  simp only [← c30426, ← c30427, ← c30428] at e_485_1
  have hr := e_485_1
  linear_combination hr

theorem publicBatchWrapper86_f9345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 11) = a (.wire 52 67) * a (.virt 10423) := by
  have c30429 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30430 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30431 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_485_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_2
  simp only [← c30429, ← c30430, ← c30431] at e_485_2
  have hr := e_485_2
  linear_combination hr

theorem publicBatchWrapper86_f9346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 15) = a (.wire 52 67) * a (.virt 10424) := by
  have c30432 := (publicBatchWrapper86_copies951 a h).1
  have c30433 := (publicBatchWrapper86_copies951 a h).2.1
  have c30434 := (publicBatchWrapper86_copies951 a h).2.2.1
  have e_485_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_3
  simp only [← c30432, ← c30433, ← c30434] at e_485_3
  have hr := e_485_3
  linear_combination hr

theorem publicBatchWrapper86_f9347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 19) = a (.wire 52 67) * a (.virt 10426) := by
  have c30435 := (publicBatchWrapper86_copies951 a h).2.2.2.1
  have c30436 := (publicBatchWrapper86_copies951 a h).2.2.2.2.1
  have c30437 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.1
  have e_485_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_4
  simp only [← c30435, ← c30436, ← c30437] at e_485_4
  have hr := e_485_4
  linear_combination hr

theorem publicBatchWrapper86_f9348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 23) = a (.wire 52 67) * a (.virt 10427) := by
  have c30438 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.1
  have c30439 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.1
  have c30440 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.1
  have e_485_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_5
  simp only [← c30438, ← c30439, ← c30440] at e_485_5
  have hr := e_485_5
  linear_combination hr

theorem publicBatchWrapper86_f9349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 27) = a (.wire 52 67) * a (.virt 10428) := by
  have c30441 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.1
  have c30442 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30443 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_6
  simp only [← c30441, ← c30442, ← c30443] at e_485_6
  have hr := e_485_6
  linear_combination hr

theorem publicBatchWrapper86_f9350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 31) = a (.wire 52 67) * a (.virt 10429) := by
  have c30444 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30445 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30446 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_7
  simp only [← c30444, ← c30445, ← c30446] at e_485_7
  have hr := e_485_7
  linear_combination hr

theorem publicBatchWrapper86_f9351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 35) = a (.wire 52 67) * a (.virt 10431) := by
  have c30447 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30448 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30449 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_8
  simp only [← c30447, ← c30448, ← c30449] at e_485_8
  have hr := e_485_8
  linear_combination hr

theorem publicBatchWrapper86_f9352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 39) = a (.wire 52 67) * a (.virt 10432) := by
  have c30450 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30451 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30452 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_9
  simp only [← c30450, ← c30451, ← c30452] at e_485_9
  have hr := e_485_9
  linear_combination hr

theorem publicBatchWrapper86_f9353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 43) = a (.wire 52 67) * a (.virt 10433) := by
  have c30453 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30454 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30455 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_10
  simp only [← c30453, ← c30454, ← c30455] at e_485_10
  have hr := e_485_10
  linear_combination hr

theorem publicBatchWrapper86_f9354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 47) = a (.wire 52 67) * a (.virt 10434) := by
  have c30456 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30457 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30458 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_11
  simp only [← c30456, ← c30457, ← c30458] at e_485_11
  have hr := e_485_11
  linear_combination hr

theorem publicBatchWrapper86_f9355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 51) = a (.wire 52 67) * a (.virt 10436) := by
  have c30459 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30460 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30461 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_12
  simp only [← c30459, ← c30460, ← c30461] at e_485_12
  have hr := e_485_12
  linear_combination hr

theorem publicBatchWrapper86_f9356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 55) = a (.wire 52 67) * a (.virt 10437) := by
  have c30462 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30463 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30464 := (publicBatchWrapper86_copies952 a h).1
  have e_485_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_13
  simp only [← c30462, ← c30463, ← c30464] at e_485_13
  have hr := e_485_13
  linear_combination hr

theorem publicBatchWrapper86_f9357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 59) = a (.wire 52 67) * a (.virt 10438) := by
  have c30465 := (publicBatchWrapper86_copies952 a h).2.1
  have c30466 := (publicBatchWrapper86_copies952 a h).2.2.1
  have c30467 := (publicBatchWrapper86_copies952 a h).2.2.2.1
  have e_485_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_14
  simp only [← c30465, ← c30466, ← c30467] at e_485_14
  have hr := e_485_14
  linear_combination hr

theorem publicBatchWrapper86_f9358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 63) = a (.wire 52 67) * a (.virt 10439) := by
  have c30468 := (publicBatchWrapper86_copies952 a h).2.2.2.2.1
  have c30469 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.1
  have c30470 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.1
  have e_485_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_15
  simp only [← c30468, ← c30469, ← c30470] at e_485_15
  have hr := e_485_15
  linear_combination hr

theorem publicBatchWrapper86_f9359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 67) = a (.wire 52 67) * a (.virt 10441) := by
  have c30471 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.1
  have c30472 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.1
  have c30473 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.1
  have e_485_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_16
  simp only [← c30471, ← c30472, ← c30473] at e_485_16
  have hr := e_485_16
  linear_combination hr

theorem publicBatchWrapper86_f9360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 71) = a (.wire 52 67) * a (.virt 10442) := by
  have c30474 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30475 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30476 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_17
  simp only [← c30474, ← c30475, ← c30476] at e_485_17
  have hr := e_485_17
  linear_combination hr

theorem publicBatchWrapper86_f9361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 75) = a (.wire 52 67) * a (.virt 10443) := by
  have c30477 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30478 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30479 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_18
  simp only [← c30477, ← c30478, ← c30479] at e_485_18
  have hr := e_485_18
  linear_combination hr

theorem publicBatchWrapper86_f9362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 79) = a (.wire 52 67) * a (.virt 10444) := by
  have c30480 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30481 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30482 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_19
  simp only [← c30480, ← c30481, ← c30482] at e_485_19
  have hr := e_485_19
  linear_combination hr

theorem publicBatchWrapper86_f9363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 3) = a (.wire 52 67) * a (.virt 10446) := by
  have c30483 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30484 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30485 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_0
  simp only [← c30483, ← c30484, ← c30485] at e_486_0
  have hr := e_486_0
  linear_combination hr

theorem publicBatchWrapper86_f9364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 7) = a (.wire 52 67) * a (.virt 10447) := by
  have c30486 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30487 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30488 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_1
  simp only [← c30486, ← c30487, ← c30488] at e_486_1
  have hr := e_486_1
  linear_combination hr

theorem publicBatchWrapper86_f9365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 11) = a (.wire 52 67) * a (.virt 10448) := by
  have c30489 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30490 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30491 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_2
  simp only [← c30489, ← c30490, ← c30491] at e_486_2
  have hr := e_486_2
  linear_combination hr

theorem publicBatchWrapper86_f9366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 15) = a (.wire 52 67) * a (.virt 10449) := by
  have c30492 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30493 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30494 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_3
  simp only [← c30492, ← c30493, ← c30494] at e_486_3
  have hr := e_486_3
  linear_combination hr

theorem publicBatchWrapper86_f9367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 19) = a (.wire 52 67) * a (.virt 10451) := by
  have c30495 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30496 := (publicBatchWrapper86_copies953 a h).1
  have c30497 := (publicBatchWrapper86_copies953 a h).2.1
  have e_486_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_4
  simp only [← c30495, ← c30496, ← c30497] at e_486_4
  have hr := e_486_4
  linear_combination hr

theorem publicBatchWrapper86_f9368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 23) = a (.wire 52 67) * a (.virt 10452) := by
  have c30498 := (publicBatchWrapper86_copies953 a h).2.2.1
  have c30499 := (publicBatchWrapper86_copies953 a h).2.2.2.1
  have c30500 := (publicBatchWrapper86_copies953 a h).2.2.2.2.1
  have e_486_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_5
  simp only [← c30498, ← c30499, ← c30500] at e_486_5
  have hr := e_486_5
  linear_combination hr

theorem publicBatchWrapper86_f9369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 27) = a (.wire 52 67) * a (.virt 10453) := by
  have c30501 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.1
  have c30502 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.1
  have c30503 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.1
  have e_486_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_6
  simp only [← c30501, ← c30502, ← c30503] at e_486_6
  have hr := e_486_6
  linear_combination hr

theorem publicBatchWrapper86_f9370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 31) = a (.wire 52 67) * a (.virt 10454) := by
  have c30504 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.1
  have c30505 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.1
  have c30506 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_486_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_7
  simp only [← c30504, ← c30505, ← c30506] at e_486_7
  have hr := e_486_7
  linear_combination hr

theorem publicBatchWrapper86_f9371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 35) = a (.wire 52 67) * a (.virt 10456) := by
  have c30507 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30508 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30509 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_8
  simp only [← c30507, ← c30508, ← c30509] at e_486_8
  have hr := e_486_8
  linear_combination hr

theorem publicBatchWrapper86_f9372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 39) = a (.wire 52 67) * a (.virt 10457) := by
  have c30510 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30511 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30512 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_9
  simp only [← c30510, ← c30511, ← c30512] at e_486_9
  have hr := e_486_9
  linear_combination hr

theorem publicBatchWrapper86_f9373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 43) = a (.wire 52 67) * a (.virt 10458) := by
  have c30513 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30514 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30515 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_10
  simp only [← c30513, ← c30514, ← c30515] at e_486_10
  have hr := e_486_10
  linear_combination hr

theorem publicBatchWrapper86_f9374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 47) = a (.wire 52 67) * a (.virt 10459) := by
  have c30516 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30517 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30518 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_11
  simp only [← c30516, ← c30517, ← c30518] at e_486_11
  have hr := e_486_11
  linear_combination hr

theorem publicBatchWrapper86_f9375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 51) = a (.wire 52 67) * a (.virt 10461) := by
  have c30519 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30520 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30521 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_12
  simp only [← c30519, ← c30520, ← c30521] at e_486_12
  have hr := e_486_12
  linear_combination hr

theorem publicBatchWrapper86_f9376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 55) = a (.wire 52 67) * a (.virt 10462) := by
  have c30522 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30523 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30524 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_13
  simp only [← c30522, ← c30523, ← c30524] at e_486_13
  have hr := e_486_13
  linear_combination hr

theorem publicBatchWrapper86_f9377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 59) = a (.wire 52 67) * a (.virt 10463) := by
  have c30525 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30526 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30527 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_486_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_14
  simp only [← c30525, ← c30526, ← c30527] at e_486_14
  have hr := e_486_14
  linear_combination hr

theorem publicBatchWrapper86_f9378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 63) = a (.wire 52 67) * a (.virt 10464) := by
  have c30528 := (publicBatchWrapper86_copies954 a h).1
  have c30529 := (publicBatchWrapper86_copies954 a h).2.1
  have c30530 := (publicBatchWrapper86_copies954 a h).2.2.1
  have e_486_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_15
  simp only [← c30528, ← c30529, ← c30530] at e_486_15
  have hr := e_486_15
  linear_combination hr

theorem publicBatchWrapper86_f9379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 67) = a (.wire 52 67) * a (.virt 10466) := by
  have c30531 := (publicBatchWrapper86_copies954 a h).2.2.2.1
  have c30532 := (publicBatchWrapper86_copies954 a h).2.2.2.2.1
  have c30533 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.1
  have e_486_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_16
  simp only [← c30531, ← c30532, ← c30533] at e_486_16
  have hr := e_486_16
  linear_combination hr

theorem publicBatchWrapper86_f9380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 71) = a (.wire 52 67) * a (.virt 10467) := by
  have c30534 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.1
  have c30535 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.1
  have c30536 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.1
  have e_486_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_17
  simp only [← c30534, ← c30535, ← c30536] at e_486_17
  have hr := e_486_17
  linear_combination hr

theorem publicBatchWrapper86_f9381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 75) = a (.wire 52 67) * a (.virt 10468) := by
  have c30537 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.1
  have c30538 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30539 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_18
  simp only [← c30537, ← c30538, ← c30539] at e_486_18
  have hr := e_486_18
  linear_combination hr

theorem publicBatchWrapper86_f9382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 79) = a (.wire 52 67) * a (.virt 10469) := by
  have c30540 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30541 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30542 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_19
  simp only [← c30540, ← c30541, ← c30542] at e_486_19
  have hr := e_486_19
  linear_combination hr

theorem publicBatchWrapper86_f9383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 3) = a (.wire 52 67) * a (.virt 10471) := by
  have c30543 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30544 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30545 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_0
  simp only [← c30543, ← c30544, ← c30545] at e_487_0
  have hr := e_487_0
  linear_combination hr

theorem publicBatchWrapper86_f9384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 7) = a (.wire 52 67) * a (.virt 10472) := by
  have c30546 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30547 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30548 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_1
  simp only [← c30546, ← c30547, ← c30548] at e_487_1
  have hr := e_487_1
  linear_combination hr

theorem publicBatchWrapper86_f9385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 11) = a (.wire 52 67) * a (.virt 10473) := by
  have c30549 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30550 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30551 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_2
  simp only [← c30549, ← c30550, ← c30551] at e_487_2
  have hr := e_487_2
  linear_combination hr

theorem publicBatchWrapper86_f9386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 15) = a (.wire 52 67) * a (.virt 10474) := by
  have c30552 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30553 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30554 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_3
  simp only [← c30552, ← c30553, ← c30554] at e_487_3
  have hr := e_487_3
  linear_combination hr

theorem publicBatchWrapper86_f9387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 19) = a (.wire 52 67) * a (.virt 10476) := by
  have c30555 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30556 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30557 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_4
  simp only [← c30555, ← c30556, ← c30557] at e_487_4
  have hr := e_487_4
  linear_combination hr

theorem publicBatchWrapper86_f9388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 23) = a (.wire 52 67) * a (.virt 10477) := by
  have c30558 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30559 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30560 := (publicBatchWrapper86_copies955 a h).1
  have e_487_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_5
  simp only [← c30558, ← c30559, ← c30560] at e_487_5
  have hr := e_487_5
  linear_combination hr

theorem publicBatchWrapper86_f9389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 27) = a (.wire 52 67) * a (.virt 10478) := by
  have c30561 := (publicBatchWrapper86_copies955 a h).2.1
  have c30562 := (publicBatchWrapper86_copies955 a h).2.2.1
  have c30563 := (publicBatchWrapper86_copies955 a h).2.2.2.1
  have e_487_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_6
  simp only [← c30561, ← c30562, ← c30563] at e_487_6
  have hr := e_487_6
  linear_combination hr

theorem publicBatchWrapper86_f9390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 31) = a (.wire 52 67) * a (.virt 10479) := by
  have c30564 := (publicBatchWrapper86_copies955 a h).2.2.2.2.1
  have c30565 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.1
  have c30566 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.1
  have e_487_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_7
  simp only [← c30564, ← c30565, ← c30566] at e_487_7
  have hr := e_487_7
  linear_combination hr

theorem publicBatchWrapper86_f9391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 35) = a (.wire 52 67) * a (.virt 10481) := by
  have c30567 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.1
  have c30568 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.1
  have c30569 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.1
  have e_487_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_8
  simp only [← c30567, ← c30568, ← c30569] at e_487_8
  have hr := e_487_8
  linear_combination hr

theorem publicBatchWrapper86_f9392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 39) = a (.wire 52 67) * a (.virt 10482) := by
  have c30570 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30571 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30572 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_9
  simp only [← c30570, ← c30571, ← c30572] at e_487_9
  have hr := e_487_9
  linear_combination hr

theorem publicBatchWrapper86_f9393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 43) = a (.wire 52 67) * a (.virt 10483) := by
  have c30573 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30574 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30575 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_10
  simp only [← c30573, ← c30574, ← c30575] at e_487_10
  have hr := e_487_10
  linear_combination hr

theorem publicBatchWrapper86_f9394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 47) = a (.wire 52 67) * a (.virt 10484) := by
  have c30576 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30577 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30578 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_11
  simp only [← c30576, ← c30577, ← c30578] at e_487_11
  have hr := e_487_11
  linear_combination hr

theorem publicBatchWrapper86_f9395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 51) = a (.wire 52 67) * a (.virt 10486) := by
  have c30579 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30580 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30581 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_12
  simp only [← c30579, ← c30580, ← c30581] at e_487_12
  have hr := e_487_12
  linear_combination hr

theorem publicBatchWrapper86_f9396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 55) = a (.wire 52 67) * a (.virt 10487) := by
  have c30582 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30583 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30584 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_13
  simp only [← c30582, ← c30583, ← c30584] at e_487_13
  have hr := e_487_13
  linear_combination hr

theorem publicBatchWrapper86_f9397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 59) = a (.wire 52 67) * a (.virt 10488) := by
  have c30585 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30586 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30587 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_14
  simp only [← c30585, ← c30586, ← c30587] at e_487_14
  have hr := e_487_14
  linear_combination hr

theorem publicBatchWrapper86_f9398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 63) = a (.wire 52 67) * a (.virt 10489) := by
  have c30588 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30589 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30590 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_15
  simp only [← c30588, ← c30589, ← c30590] at e_487_15
  have hr := e_487_15
  linear_combination hr

theorem publicBatchWrapper86_f9399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 67) = a (.wire 52 67) * a (.virt 10491) := by
  have c30591 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30592 := (publicBatchWrapper86_copies956 a h).1
  have c30593 := (publicBatchWrapper86_copies956 a h).2.1
  have e_487_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_16
  simp only [← c30591, ← c30592, ← c30593] at e_487_16
  have hr := e_487_16
  linear_combination hr

theorem publicBatchWrapper86_f9400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 71) = a (.wire 52 67) * a (.virt 10492) := by
  have c30594 := (publicBatchWrapper86_copies956 a h).2.2.1
  have c30595 := (publicBatchWrapper86_copies956 a h).2.2.2.1
  have c30596 := (publicBatchWrapper86_copies956 a h).2.2.2.2.1
  have e_487_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_17
  simp only [← c30594, ← c30595, ← c30596] at e_487_17
  have hr := e_487_17
  linear_combination hr

theorem publicBatchWrapper86_f9401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 75) = a (.wire 52 67) * a (.virt 10493) := by
  have c30597 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.1
  have c30598 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.1
  have c30599 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.1
  have e_487_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_18
  simp only [← c30597, ← c30598, ← c30599] at e_487_18
  have hr := e_487_18
  linear_combination hr

theorem publicBatchWrapper86_f9402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 79) = a (.wire 52 67) * a (.virt 10494) := by
  have c30600 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.1
  have c30601 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.1
  have c30602 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_487_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_19
  simp only [← c30600, ← c30601, ← c30602] at e_487_19
  have hr := e_487_19
  linear_combination hr

theorem publicBatchWrapper86_f9403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 3) = a (.wire 52 67) * a (.virt 10496) := by
  have c30603 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30604 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30605 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_0
  simp only [← c30603, ← c30604, ← c30605] at e_488_0
  have hr := e_488_0
  linear_combination hr

theorem publicBatchWrapper86_f9404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 7) = a (.wire 52 67) * a (.virt 10497) := by
  have c30606 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30607 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30608 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_1
  simp only [← c30606, ← c30607, ← c30608] at e_488_1
  have hr := e_488_1
  linear_combination hr

theorem publicBatchWrapper86_f9405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 11) = a (.wire 52 67) * a (.virt 10498) := by
  have c30609 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30610 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30611 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_2
  simp only [← c30609, ← c30610, ← c30611] at e_488_2
  have hr := e_488_2
  linear_combination hr

theorem publicBatchWrapper86_f9406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 15) = a (.wire 52 67) * a (.virt 10499) := by
  have c30612 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30613 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30614 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_3
  simp only [← c30612, ← c30613, ← c30614] at e_488_3
  have hr := e_488_3
  linear_combination hr

theorem publicBatchWrapper86_f9407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 19) = a (.wire 52 67) * a (.virt 10501) := by
  have c30615 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30616 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30617 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_4
  simp only [← c30615, ← c30616, ← c30617] at e_488_4
  have hr := e_488_4
  linear_combination hr

theorem publicBatchWrapper86_f9408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 23) = a (.wire 52 67) * a (.virt 10502) := by
  have c30618 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30619 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30620 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_5
  simp only [← c30618, ← c30619, ← c30620] at e_488_5
  have hr := e_488_5
  linear_combination hr

theorem publicBatchWrapper86_f9409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 27) = a (.wire 52 67) * a (.virt 10503) := by
  have c30621 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30622 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30623 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_488_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_6
  simp only [← c30621, ← c30622, ← c30623] at e_488_6
  have hr := e_488_6
  linear_combination hr

theorem publicBatchWrapper86_f9410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 31) = a (.wire 52 67) * a (.virt 10504) := by
  have c30624 := (publicBatchWrapper86_copies957 a h).1
  have c30625 := (publicBatchWrapper86_copies957 a h).2.1
  have c30626 := (publicBatchWrapper86_copies957 a h).2.2.1
  have e_488_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_7
  simp only [← c30624, ← c30625, ← c30626] at e_488_7
  have hr := e_488_7
  linear_combination hr

theorem publicBatchWrapper86_f9411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 35) = a (.wire 52 67) * a (.virt 10506) := by
  have c30627 := (publicBatchWrapper86_copies957 a h).2.2.2.1
  have c30628 := (publicBatchWrapper86_copies957 a h).2.2.2.2.1
  have c30629 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.1
  have e_488_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_8
  simp only [← c30627, ← c30628, ← c30629] at e_488_8
  have hr := e_488_8
  linear_combination hr

theorem publicBatchWrapper86_f9412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 39) = a (.wire 52 67) * a (.virt 10507) := by
  have c30630 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.1
  have c30631 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.1
  have c30632 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.1
  have e_488_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_9
  simp only [← c30630, ← c30631, ← c30632] at e_488_9
  have hr := e_488_9
  linear_combination hr

theorem publicBatchWrapper86_f9413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 43) = a (.wire 52 67) * a (.virt 10508) := by
  have c30633 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.1
  have c30634 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30635 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_10
  simp only [← c30633, ← c30634, ← c30635] at e_488_10
  have hr := e_488_10
  linear_combination hr

theorem publicBatchWrapper86_f9414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 47) = a (.wire 52 67) * a (.virt 10509) := by
  have c30636 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30637 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30638 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_11
  simp only [← c30636, ← c30637, ← c30638] at e_488_11
  have hr := e_488_11
  linear_combination hr

theorem publicBatchWrapper86_f9415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 51) = a (.wire 52 67) * a (.virt 10511) := by
  have c30639 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30640 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30641 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_12
  simp only [← c30639, ← c30640, ← c30641] at e_488_12
  have hr := e_488_12
  linear_combination hr

theorem publicBatchWrapper86_f9416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 55) = a (.wire 52 67) * a (.virt 10512) := by
  have c30642 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30643 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30644 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_13
  simp only [← c30642, ← c30643, ← c30644] at e_488_13
  have hr := e_488_13
  linear_combination hr

theorem publicBatchWrapper86_f9417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 59) = a (.wire 52 67) * a (.virt 10513) := by
  have c30645 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30646 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30647 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_14
  simp only [← c30645, ← c30646, ← c30647] at e_488_14
  have hr := e_488_14
  linear_combination hr

theorem publicBatchWrapper86_f9418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 63) = a (.wire 52 67) * a (.virt 10514) := by
  have c30648 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30649 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30650 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_15
  simp only [← c30648, ← c30649, ← c30650] at e_488_15
  have hr := e_488_15
  linear_combination hr

theorem publicBatchWrapper86_f9419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 67) = a (.wire 52 67) * a (.virt 10516) := by
  have c30651 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30652 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30653 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_16
  simp only [← c30651, ← c30652, ← c30653] at e_488_16
  have hr := e_488_16
  linear_combination hr

theorem publicBatchWrapper86_f9420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 71) = a (.wire 52 67) * a (.virt 10517) := by
  have c30654 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30655 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30656 := (publicBatchWrapper86_copies958 a h).1
  have e_488_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_17
  simp only [← c30654, ← c30655, ← c30656] at e_488_17
  have hr := e_488_17
  linear_combination hr

theorem publicBatchWrapper86_f9421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 75) = a (.wire 52 67) * a (.virt 10518) := by
  have c30657 := (publicBatchWrapper86_copies958 a h).2.1
  have c30658 := (publicBatchWrapper86_copies958 a h).2.2.1
  have c30659 := (publicBatchWrapper86_copies958 a h).2.2.2.1
  have e_488_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_18
  simp only [← c30657, ← c30658, ← c30659] at e_488_18
  have hr := e_488_18
  linear_combination hr

theorem publicBatchWrapper86_f9422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 79) = a (.wire 52 67) * a (.virt 10519) := by
  have c30660 := (publicBatchWrapper86_copies958 a h).2.2.2.2.1
  have c30661 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.1
  have c30662 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.1
  have e_488_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_19
  simp only [← c30660, ← c30661, ← c30662] at e_488_19
  have hr := e_488_19
  linear_combination hr

theorem publicBatchWrapper86_f9423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 3) = a (.wire 52 67) * a (.virt 10521) := by
  have c30663 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.1
  have c30664 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.1
  have c30665 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.1
  have e_489_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_0
  simp only [← c30663, ← c30664, ← c30665] at e_489_0
  have hr := e_489_0
  linear_combination hr

theorem publicBatchWrapper86_f9424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 7) = a (.wire 52 67) * a (.virt 10522) := by
  have c30666 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30667 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30668 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_1
  simp only [← c30666, ← c30667, ← c30668] at e_489_1
  have hr := e_489_1
  linear_combination hr

theorem publicBatchWrapper86_f9425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 11) = a (.wire 52 67) * a (.virt 10523) := by
  have c30669 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30670 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30671 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_2
  simp only [← c30669, ← c30670, ← c30671] at e_489_2
  have hr := e_489_2
  linear_combination hr

theorem publicBatchWrapper86_f9426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 15) = a (.wire 52 67) * a (.virt 10524) := by
  have c30672 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30673 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30674 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_3
  simp only [← c30672, ← c30673, ← c30674] at e_489_3
  have hr := e_489_3
  linear_combination hr

theorem publicBatchWrapper86_f9427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 19) = a (.wire 52 67) * a (.virt 10526) := by
  have c30675 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30676 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30677 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_4
  simp only [← c30675, ← c30676, ← c30677] at e_489_4
  have hr := e_489_4
  linear_combination hr

theorem publicBatchWrapper86_f9428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 23) = a (.wire 52 67) * a (.virt 10527) := by
  have c30678 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30679 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30680 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_5
  simp only [← c30678, ← c30679, ← c30680] at e_489_5
  have hr := e_489_5
  linear_combination hr

theorem publicBatchWrapper86_f9429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 27) = a (.wire 52 67) * a (.virt 10528) := by
  have c30681 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30682 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30683 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_6
  simp only [← c30681, ← c30682, ← c30683] at e_489_6
  have hr := e_489_6
  linear_combination hr

theorem publicBatchWrapper86_f9430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 31) = a (.wire 52 67) * a (.virt 10529) := by
  have c30684 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30685 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30686 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_7
  simp only [← c30684, ← c30685, ← c30686] at e_489_7
  have hr := e_489_7
  linear_combination hr

theorem publicBatchWrapper86_f9431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 35) = a (.wire 52 67) * a (.virt 10531) := by
  have c30687 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30688 := (publicBatchWrapper86_copies959 a h).1
  have c30689 := (publicBatchWrapper86_copies959 a h).2.1
  have e_489_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_8
  simp only [← c30687, ← c30688, ← c30689] at e_489_8
  have hr := e_489_8
  linear_combination hr

theorem publicBatchWrapper86_f9432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 39) = a (.wire 52 67) * a (.virt 10532) := by
  have c30690 := (publicBatchWrapper86_copies959 a h).2.2.1
  have c30691 := (publicBatchWrapper86_copies959 a h).2.2.2.1
  have c30692 := (publicBatchWrapper86_copies959 a h).2.2.2.2.1
  have e_489_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_9
  simp only [← c30690, ← c30691, ← c30692] at e_489_9
  have hr := e_489_9
  linear_combination hr

theorem publicBatchWrapper86_f9433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 43) = a (.wire 52 67) * a (.virt 10533) := by
  have c30693 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.1
  have c30694 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.1
  have c30695 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.1
  have e_489_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_10
  simp only [← c30693, ← c30694, ← c30695] at e_489_10
  have hr := e_489_10
  linear_combination hr

theorem publicBatchWrapper86_f9434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 47) = a (.wire 52 67) * a (.virt 10534) := by
  have c30696 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.1
  have c30697 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.1
  have c30698 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_489_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_11
  simp only [← c30696, ← c30697, ← c30698] at e_489_11
  have hr := e_489_11
  linear_combination hr

theorem publicBatchWrapper86_f9435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 51) = a (.wire 52 67) * a (.virt 10536) := by
  have c30699 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30700 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30701 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_12
  simp only [← c30699, ← c30700, ← c30701] at e_489_12
  have hr := e_489_12
  linear_combination hr

theorem publicBatchWrapper86_f9436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 55) = a (.wire 52 67) * a (.virt 10537) := by
  have c30702 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30703 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30704 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_13
  simp only [← c30702, ← c30703, ← c30704] at e_489_13
  have hr := e_489_13
  linear_combination hr

theorem publicBatchWrapper86_f9437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 59) = a (.wire 52 67) * a (.virt 10538) := by
  have c30705 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30706 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30707 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_14
  simp only [← c30705, ← c30706, ← c30707] at e_489_14
  have hr := e_489_14
  linear_combination hr

theorem publicBatchWrapper86_f9438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 63) = a (.wire 52 67) * a (.virt 10539) := by
  have c30708 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30709 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30710 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_15
  simp only [← c30708, ← c30709, ← c30710] at e_489_15
  have hr := e_489_15
  linear_combination hr

theorem publicBatchWrapper86_f9439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 67) = a (.wire 52 67) * a (.virt 10541) := by
  have c30711 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30712 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30713 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_16
  simp only [← c30711, ← c30712, ← c30713] at e_489_16
  have hr := e_489_16
  linear_combination hr

theorem publicBatchWrapper86_f9440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 71) = a (.wire 52 67) * a (.virt 10542) := by
  have c30714 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30715 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30716 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_17
  simp only [← c30714, ← c30715, ← c30716] at e_489_17
  have hr := e_489_17
  linear_combination hr

theorem publicBatchWrapper86_f9441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 75) = a (.wire 52 67) * a (.virt 10543) := by
  have c30717 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30718 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30719 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_489_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_18
  simp only [← c30717, ← c30718, ← c30719] at e_489_18
  have hr := e_489_18
  linear_combination hr

theorem publicBatchWrapper86_f9442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 79) = a (.wire 52 67) * a (.virt 10544) := by
  have c30720 := (publicBatchWrapper86_copies960 a h).1
  have c30721 := (publicBatchWrapper86_copies960 a h).2.1
  have c30722 := (publicBatchWrapper86_copies960 a h).2.2.1
  have e_489_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_19
  simp only [← c30720, ← c30721, ← c30722] at e_489_19
  have hr := e_489_19
  linear_combination hr

theorem publicBatchWrapper86_f9443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 3) = a (.wire 52 67) * a (.virt 10546) := by
  have c30723 := (publicBatchWrapper86_copies960 a h).2.2.2.1
  have c30724 := (publicBatchWrapper86_copies960 a h).2.2.2.2.1
  have c30725 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.1
  have e_490_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_0
  simp only [← c30723, ← c30724, ← c30725] at e_490_0
  have hr := e_490_0
  linear_combination hr

theorem publicBatchWrapper86_f9444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 7) = a (.wire 52 67) * a (.virt 10547) := by
  have c30726 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.1
  have c30727 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.1
  have c30728 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.1
  have e_490_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_1
  simp only [← c30726, ← c30727, ← c30728] at e_490_1
  have hr := e_490_1
  linear_combination hr

theorem publicBatchWrapper86_f9445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 11) = a (.wire 52 67) * a (.virt 10548) := by
  have c30729 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.1
  have c30730 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30731 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_2
  simp only [← c30729, ← c30730, ← c30731] at e_490_2
  have hr := e_490_2
  linear_combination hr

theorem publicBatchWrapper86_f9446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 15) = a (.wire 52 67) * a (.virt 10549) := by
  have c30732 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30733 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30734 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_3
  simp only [← c30732, ← c30733, ← c30734] at e_490_3
  have hr := e_490_3
  linear_combination hr

theorem publicBatchWrapper86_f9447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 19) = a (.wire 52 67) * a (.virt 10551) := by
  have c30735 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30736 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30737 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_4
  simp only [← c30735, ← c30736, ← c30737] at e_490_4
  have hr := e_490_4
  linear_combination hr

theorem publicBatchWrapper86_f9448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 23) = a (.wire 52 67) * a (.virt 10552) := by
  have c30738 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30739 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30740 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_5
  simp only [← c30738, ← c30739, ← c30740] at e_490_5
  have hr := e_490_5
  linear_combination hr

theorem publicBatchWrapper86_f9449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 27) = a (.wire 52 67) * a (.virt 10553) := by
  have c30741 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30742 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30743 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_6
  simp only [← c30741, ← c30742, ← c30743] at e_490_6
  have hr := e_490_6
  linear_combination hr

theorem publicBatchWrapper86_f9450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 31) = a (.wire 52 67) * a (.virt 10554) := by
  have c30744 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30745 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30746 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_7
  simp only [← c30744, ← c30745, ← c30746] at e_490_7
  have hr := e_490_7
  linear_combination hr

theorem publicBatchWrapper86_f9451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 35) = a (.wire 52 67) * a (.virt 10556) := by
  have c30747 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30748 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30749 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_8
  simp only [← c30747, ← c30748, ← c30749] at e_490_8
  have hr := e_490_8
  linear_combination hr

theorem publicBatchWrapper86_f9452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 39) = a (.wire 52 67) * a (.virt 10557) := by
  have c30750 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30751 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30752 := (publicBatchWrapper86_copies961 a h).1
  have e_490_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_9
  simp only [← c30750, ← c30751, ← c30752] at e_490_9
  have hr := e_490_9
  linear_combination hr

theorem publicBatchWrapper86_f9453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 43) = a (.wire 52 67) * a (.virt 10558) := by
  have c30753 := (publicBatchWrapper86_copies961 a h).2.1
  have c30754 := (publicBatchWrapper86_copies961 a h).2.2.1
  have c30755 := (publicBatchWrapper86_copies961 a h).2.2.2.1
  have e_490_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_10
  simp only [← c30753, ← c30754, ← c30755] at e_490_10
  have hr := e_490_10
  linear_combination hr

theorem publicBatchWrapper86_f9454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 47) = a (.wire 52 67) * a (.virt 10559) := by
  have c30756 := (publicBatchWrapper86_copies961 a h).2.2.2.2.1
  have c30757 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.1
  have c30758 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.1
  have e_490_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_11
  simp only [← c30756, ← c30757, ← c30758] at e_490_11
  have hr := e_490_11
  linear_combination hr

theorem publicBatchWrapper86_f9455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 51) = a (.wire 52 67) * a (.virt 10561) := by
  have c30759 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.1
  have c30760 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.1
  have c30761 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.1
  have e_490_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_12
  simp only [← c30759, ← c30760, ← c30761] at e_490_12
  have hr := e_490_12
  linear_combination hr

theorem publicBatchWrapper86_f9456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 55) = a (.wire 52 67) * a (.virt 10562) := by
  have c30762 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30763 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30764 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_13
  simp only [← c30762, ← c30763, ← c30764] at e_490_13
  have hr := e_490_13
  linear_combination hr

theorem publicBatchWrapper86_f9457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 59) = a (.wire 52 67) * a (.virt 10563) := by
  have c30765 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30766 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30767 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_14
  simp only [← c30765, ← c30766, ← c30767] at e_490_14
  have hr := e_490_14
  linear_combination hr

theorem publicBatchWrapper86_f9458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 63) = a (.wire 52 67) * a (.virt 10564) := by
  have c30768 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30769 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30770 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_15
  simp only [← c30768, ← c30769, ← c30770] at e_490_15
  have hr := e_490_15
  linear_combination hr

theorem publicBatchWrapper86_f9459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 67) = a (.wire 52 67) * a (.virt 10566) := by
  have c30771 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30772 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30773 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_16
  simp only [← c30771, ← c30772, ← c30773] at e_490_16
  have hr := e_490_16
  linear_combination hr

theorem publicBatchWrapper86_f9460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 71) = a (.wire 52 67) * a (.virt 10567) := by
  have c30774 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30775 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30776 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_17
  simp only [← c30774, ← c30775, ← c30776] at e_490_17
  have hr := e_490_17
  linear_combination hr

theorem publicBatchWrapper86_f9461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 75) = a (.wire 52 67) * a (.virt 10568) := by
  have c30777 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30778 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30779 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_18
  simp only [← c30777, ← c30778, ← c30779] at e_490_18
  have hr := e_490_18
  linear_combination hr

theorem publicBatchWrapper86_f9462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 79) = a (.wire 52 67) * a (.virt 10569) := by
  have c30780 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30781 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30782 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_19
  simp only [← c30780, ← c30781, ← c30782] at e_490_19
  have hr := e_490_19
  linear_combination hr

theorem publicBatchWrapper86_f9463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 3) = a (.wire 55 23) * a (.virt 10611) := by
  have c30783 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30784 := (publicBatchWrapper86_copies962 a h).1
  have c30785 := (publicBatchWrapper86_copies962 a h).2.1
  have e_491_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_0
  simp only [← c30783, ← c30784, ← c30785] at e_491_0
  have hr := e_491_0
  linear_combination hr

theorem publicBatchWrapper86_f9464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 7) = a (.wire 55 23) * a (.virt 10612) := by
  have c30786 := (publicBatchWrapper86_copies962 a h).2.2.1
  have c30787 := (publicBatchWrapper86_copies962 a h).2.2.2.1
  have c30788 := (publicBatchWrapper86_copies962 a h).2.2.2.2.1
  have e_491_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_1
  simp only [← c30786, ← c30787, ← c30788] at e_491_1
  have hr := e_491_1
  linear_combination hr

theorem publicBatchWrapper86_f9465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 11) = a (.wire 55 23) * a (.virt 10613) := by
  have c30789 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.1
  have c30790 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.1
  have c30791 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.1
  have e_491_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_2
  simp only [← c30789, ← c30790, ← c30791] at e_491_2
  have hr := e_491_2
  linear_combination hr

theorem publicBatchWrapper86_f9466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 15) = a (.wire 55 23) * a (.virt 10614) := by
  have c30792 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.1
  have c30793 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.1
  have c30794 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_491_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_3
  simp only [← c30792, ← c30793, ← c30794] at e_491_3
  have hr := e_491_3
  linear_combination hr

theorem publicBatchWrapper86_f9467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 19) = a (.wire 55 23) * a (.virt 10616) := by
  have c30795 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30796 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30797 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_4
  simp only [← c30795, ← c30796, ← c30797] at e_491_4
  have hr := e_491_4
  linear_combination hr

theorem publicBatchWrapper86_f9468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 23) = a (.wire 55 23) * a (.virt 10617) := by
  have c30798 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30799 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30800 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_5
  simp only [← c30798, ← c30799, ← c30800] at e_491_5
  have hr := e_491_5
  linear_combination hr

theorem publicBatchWrapper86_f9469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 27) = a (.wire 55 23) * a (.virt 10618) := by
  have c30801 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30802 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30803 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_6
  simp only [← c30801, ← c30802, ← c30803] at e_491_6
  have hr := e_491_6
  linear_combination hr

theorem publicBatchWrapper86_f9470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 31) = a (.wire 55 23) * a (.virt 10619) := by
  have c30804 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30805 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30806 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_7
  simp only [← c30804, ← c30805, ← c30806] at e_491_7
  have hr := e_491_7
  linear_combination hr

theorem publicBatchWrapper86_f9471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 35) = a (.wire 55 23) * a (.virt 10621) := by
  have c30807 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30808 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30809 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_8
  simp only [← c30807, ← c30808, ← c30809] at e_491_8
  have hr := e_491_8
  linear_combination hr

theorem publicBatchWrapper86_f9472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 39) = a (.wire 55 23) * a (.virt 10622) := by
  have c30810 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30811 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30812 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_9
  simp only [← c30810, ← c30811, ← c30812] at e_491_9
  have hr := e_491_9
  linear_combination hr

theorem publicBatchWrapper86_f9473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 43) = a (.wire 55 23) * a (.virt 10623) := by
  have c30813 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30814 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30815 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_491_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_10
  simp only [← c30813, ← c30814, ← c30815] at e_491_10
  have hr := e_491_10
  linear_combination hr

theorem publicBatchWrapper86_f9474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 47) = a (.wire 55 23) * a (.virt 10624) := by
  have c30816 := (publicBatchWrapper86_copies963 a h).1
  have c30817 := (publicBatchWrapper86_copies963 a h).2.1
  have c30818 := (publicBatchWrapper86_copies963 a h).2.2.1
  have e_491_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_11
  simp only [← c30816, ← c30817, ← c30818] at e_491_11
  have hr := e_491_11
  linear_combination hr

theorem publicBatchWrapper86_f9475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 51) = a (.wire 55 23) * a (.virt 10626) := by
  have c30819 := (publicBatchWrapper86_copies963 a h).2.2.2.1
  have c30820 := (publicBatchWrapper86_copies963 a h).2.2.2.2.1
  have c30821 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.1
  have e_491_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_12
  simp only [← c30819, ← c30820, ← c30821] at e_491_12
  have hr := e_491_12
  linear_combination hr

theorem publicBatchWrapper86_f9476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 55) = a (.wire 55 23) * a (.virt 10627) := by
  have c30822 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.1
  have c30823 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.1
  have c30824 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.1
  have e_491_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_13
  simp only [← c30822, ← c30823, ← c30824] at e_491_13
  have hr := e_491_13
  linear_combination hr

theorem publicBatchWrapper86_f9477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 59) = a (.wire 55 23) * a (.virt 10628) := by
  have c30825 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.1
  have c30826 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30827 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_14
  simp only [← c30825, ← c30826, ← c30827] at e_491_14
  have hr := e_491_14
  linear_combination hr

theorem publicBatchWrapper86_f9478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 63) = a (.wire 55 23) * a (.virt 10629) := by
  have c30828 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30829 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30830 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_15
  simp only [← c30828, ← c30829, ← c30830] at e_491_15
  have hr := e_491_15
  linear_combination hr

theorem publicBatchWrapper86_f9479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 67) = a (.wire 55 23) * a (.virt 10631) := by
  have c30831 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30832 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30833 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_16
  simp only [← c30831, ← c30832, ← c30833] at e_491_16
  have hr := e_491_16
  linear_combination hr

theorem publicBatchWrapper86_f9480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 71) = a (.wire 55 23) * a (.virt 10632) := by
  have c30834 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30835 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30836 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_17
  simp only [← c30834, ← c30835, ← c30836] at e_491_17
  have hr := e_491_17
  linear_combination hr

theorem publicBatchWrapper86_f9481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 75) = a (.wire 55 23) * a (.virt 10633) := by
  have c30837 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30838 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30839 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_18
  simp only [← c30837, ← c30838, ← c30839] at e_491_18
  have hr := e_491_18
  linear_combination hr

theorem publicBatchWrapper86_f9482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 79) = a (.wire 55 23) * a (.virt 10634) := by
  have c30840 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30841 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30842 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_19
  simp only [← c30840, ← c30841, ← c30842] at e_491_19
  have hr := e_491_19
  linear_combination hr

theorem publicBatchWrapper86_f9483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 3) = a (.wire 55 23) * a (.virt 10636) := by
  have c30843 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30844 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30845 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_0
  simp only [← c30843, ← c30844, ← c30845] at e_492_0
  have hr := e_492_0
  linear_combination hr

theorem publicBatchWrapper86_f9484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 7) = a (.wire 55 23) * a (.virt 10637) := by
  have c30846 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30847 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30848 := (publicBatchWrapper86_copies964 a h).1
  have e_492_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_1
  simp only [← c30846, ← c30847, ← c30848] at e_492_1
  have hr := e_492_1
  linear_combination hr

theorem publicBatchWrapper86_f9485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 11) = a (.wire 55 23) * a (.virt 10638) := by
  have c30849 := (publicBatchWrapper86_copies964 a h).2.1
  have c30850 := (publicBatchWrapper86_copies964 a h).2.2.1
  have c30851 := (publicBatchWrapper86_copies964 a h).2.2.2.1
  have e_492_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_2
  simp only [← c30849, ← c30850, ← c30851] at e_492_2
  have hr := e_492_2
  linear_combination hr

theorem publicBatchWrapper86_f9486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 15) = a (.wire 55 23) * a (.virt 10639) := by
  have c30852 := (publicBatchWrapper86_copies964 a h).2.2.2.2.1
  have c30853 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.1
  have c30854 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.1
  have e_492_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_3
  simp only [← c30852, ← c30853, ← c30854] at e_492_3
  have hr := e_492_3
  linear_combination hr

theorem publicBatchWrapper86_f9487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 19) = a (.wire 55 23) * a (.virt 10641) := by
  have c30855 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.1
  have c30856 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.1
  have c30857 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.1
  have e_492_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_4
  simp only [← c30855, ← c30856, ← c30857] at e_492_4
  have hr := e_492_4
  linear_combination hr

theorem publicBatchWrapper86_f9488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 23) = a (.wire 55 23) * a (.virt 10642) := by
  have c30858 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30859 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30860 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_5
  simp only [← c30858, ← c30859, ← c30860] at e_492_5
  have hr := e_492_5
  linear_combination hr

theorem publicBatchWrapper86_f9489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 27) = a (.wire 55 23) * a (.virt 10643) := by
  have c30861 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30862 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30863 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_6
  simp only [← c30861, ← c30862, ← c30863] at e_492_6
  have hr := e_492_6
  linear_combination hr

theorem publicBatchWrapper86_f9490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 31) = a (.wire 55 23) * a (.virt 10644) := by
  have c30864 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30865 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30866 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_7
  simp only [← c30864, ← c30865, ← c30866] at e_492_7
  have hr := e_492_7
  linear_combination hr

theorem publicBatchWrapper86_f9491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 35) = a (.wire 55 23) * a (.virt 10646) := by
  have c30867 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30868 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30869 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_8
  simp only [← c30867, ← c30868, ← c30869] at e_492_8
  have hr := e_492_8
  linear_combination hr

theorem publicBatchWrapper86_f9492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 39) = a (.wire 55 23) * a (.virt 10647) := by
  have c30870 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30871 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30872 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_9
  simp only [← c30870, ← c30871, ← c30872] at e_492_9
  have hr := e_492_9
  linear_combination hr

theorem publicBatchWrapper86_f9493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 43) = a (.wire 55 23) * a (.virt 10648) := by
  have c30873 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30874 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30875 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_10
  simp only [← c30873, ← c30874, ← c30875] at e_492_10
  have hr := e_492_10
  linear_combination hr

theorem publicBatchWrapper86_f9494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 47) = a (.wire 55 23) * a (.virt 10649) := by
  have c30876 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30877 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30878 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_11
  simp only [← c30876, ← c30877, ← c30878] at e_492_11
  have hr := e_492_11
  linear_combination hr

theorem publicBatchWrapper86_f9495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 51) = a (.wire 55 23) * a (.virt 10651) := by
  have c30879 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30880 := (publicBatchWrapper86_copies965 a h).1
  have c30881 := (publicBatchWrapper86_copies965 a h).2.1
  have e_492_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_12
  simp only [← c30879, ← c30880, ← c30881] at e_492_12
  have hr := e_492_12
  linear_combination hr

theorem publicBatchWrapper86_f9496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 55) = a (.wire 55 23) * a (.virt 10652) := by
  have c30882 := (publicBatchWrapper86_copies965 a h).2.2.1
  have c30883 := (publicBatchWrapper86_copies965 a h).2.2.2.1
  have c30884 := (publicBatchWrapper86_copies965 a h).2.2.2.2.1
  have e_492_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_13
  simp only [← c30882, ← c30883, ← c30884] at e_492_13
  have hr := e_492_13
  linear_combination hr

theorem publicBatchWrapper86_f9497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 59) = a (.wire 55 23) * a (.virt 10653) := by
  have c30885 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.1
  have c30886 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.1
  have c30887 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.1
  have e_492_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_14
  simp only [← c30885, ← c30886, ← c30887] at e_492_14
  have hr := e_492_14
  linear_combination hr

theorem publicBatchWrapper86_f9498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 63) = a (.wire 55 23) * a (.virt 10654) := by
  have c30888 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.1
  have c30889 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.1
  have c30890 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_492_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_15
  simp only [← c30888, ← c30889, ← c30890] at e_492_15
  have hr := e_492_15
  linear_combination hr

theorem publicBatchWrapper86_f9499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 67) = a (.wire 55 23) * a (.virt 10656) := by
  have c30891 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30892 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30893 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_16
  simp only [← c30891, ← c30892, ← c30893] at e_492_16
  have hr := e_492_16
  linear_combination hr

theorem publicBatchWrapper86_f9500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 71) = a (.wire 55 23) * a (.virt 10657) := by
  have c30894 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30895 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30896 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_17
  simp only [← c30894, ← c30895, ← c30896] at e_492_17
  have hr := e_492_17
  linear_combination hr

theorem publicBatchWrapper86_f9501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 75) = a (.wire 55 23) * a (.virt 10658) := by
  have c30897 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30898 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30899 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_18
  simp only [← c30897, ← c30898, ← c30899] at e_492_18
  have hr := e_492_18
  linear_combination hr

theorem publicBatchWrapper86_f9502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 79) = a (.wire 55 23) * a (.virt 10659) := by
  have c30900 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30901 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30902 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_19
  simp only [← c30900, ← c30901, ← c30902] at e_492_19
  have hr := e_492_19
  linear_combination hr

theorem publicBatchWrapper86_f9503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 3) = a (.wire 55 23) * a (.virt 10661) := by
  have c30903 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30904 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30905 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_0
  simp only [← c30903, ← c30904, ← c30905] at e_493_0
  have hr := e_493_0
  linear_combination hr

theorem publicBatchWrapper86_f9504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 7) = a (.wire 55 23) * a (.virt 10662) := by
  have c30906 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30907 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30908 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_1
  simp only [← c30906, ← c30907, ← c30908] at e_493_1
  have hr := e_493_1
  linear_combination hr

theorem publicBatchWrapper86_f9505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 11) = a (.wire 55 23) * a (.virt 10663) := by
  have c30909 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30910 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30911 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_493_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_2
  simp only [← c30909, ← c30910, ← c30911] at e_493_2
  have hr := e_493_2
  linear_combination hr

theorem publicBatchWrapper86_f9506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 15) = a (.wire 55 23) * a (.virt 10664) := by
  have c30912 := (publicBatchWrapper86_copies966 a h).1
  have c30913 := (publicBatchWrapper86_copies966 a h).2.1
  have c30914 := (publicBatchWrapper86_copies966 a h).2.2.1
  have e_493_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_3
  simp only [← c30912, ← c30913, ← c30914] at e_493_3
  have hr := e_493_3
  linear_combination hr

theorem publicBatchWrapper86_f9507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 19) = a (.wire 55 23) * a (.virt 10666) := by
  have c30915 := (publicBatchWrapper86_copies966 a h).2.2.2.1
  have c30916 := (publicBatchWrapper86_copies966 a h).2.2.2.2.1
  have c30917 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.1
  have e_493_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_4
  simp only [← c30915, ← c30916, ← c30917] at e_493_4
  have hr := e_493_4
  linear_combination hr

theorem publicBatchWrapper86_f9508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 23) = a (.wire 55 23) * a (.virt 10667) := by
  have c30918 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.1
  have c30919 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.1
  have c30920 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.1
  have e_493_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_5
  simp only [← c30918, ← c30919, ← c30920] at e_493_5
  have hr := e_493_5
  linear_combination hr

theorem publicBatchWrapper86_f9509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 27) = a (.wire 55 23) * a (.virt 10668) := by
  have c30921 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.1
  have c30922 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30923 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_6
  simp only [← c30921, ← c30922, ← c30923] at e_493_6
  have hr := e_493_6
  linear_combination hr

theorem publicBatchWrapper86_f9510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 31) = a (.wire 55 23) * a (.virt 10669) := by
  have c30924 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30925 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30926 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_7
  simp only [← c30924, ← c30925, ← c30926] at e_493_7
  have hr := e_493_7
  linear_combination hr

theorem publicBatchWrapper86_f9511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 35) = a (.wire 55 23) * a (.virt 10671) := by
  have c30927 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30928 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30929 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_8
  simp only [← c30927, ← c30928, ← c30929] at e_493_8
  have hr := e_493_8
  linear_combination hr

theorem publicBatchWrapper86_f9512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 39) = a (.wire 55 23) * a (.virt 10672) := by
  have c30930 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30931 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30932 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_9
  simp only [← c30930, ← c30931, ← c30932] at e_493_9
  have hr := e_493_9
  linear_combination hr

theorem publicBatchWrapper86_f9513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 43) = a (.wire 55 23) * a (.virt 10673) := by
  have c30933 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30934 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30935 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_10
  simp only [← c30933, ← c30934, ← c30935] at e_493_10
  have hr := e_493_10
  linear_combination hr

theorem publicBatchWrapper86_f9514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 47) = a (.wire 55 23) * a (.virt 10674) := by
  have c30936 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30937 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30938 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_11
  simp only [← c30936, ← c30937, ← c30938] at e_493_11
  have hr := e_493_11
  linear_combination hr

theorem publicBatchWrapper86_f9515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 51) = a (.wire 55 23) * a (.virt 10676) := by
  have c30939 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30940 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30941 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_12
  simp only [← c30939, ← c30940, ← c30941] at e_493_12
  have hr := e_493_12
  linear_combination hr

theorem publicBatchWrapper86_f9516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 55) = a (.wire 55 23) * a (.virt 10677) := by
  have c30942 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30943 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30944 := (publicBatchWrapper86_copies967 a h).1
  have e_493_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_13
  simp only [← c30942, ← c30943, ← c30944] at e_493_13
  have hr := e_493_13
  linear_combination hr

theorem publicBatchWrapper86_f9517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 59) = a (.wire 55 23) * a (.virt 10678) := by
  have c30945 := (publicBatchWrapper86_copies967 a h).2.1
  have c30946 := (publicBatchWrapper86_copies967 a h).2.2.1
  have c30947 := (publicBatchWrapper86_copies967 a h).2.2.2.1
  have e_493_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_14
  simp only [← c30945, ← c30946, ← c30947] at e_493_14
  have hr := e_493_14
  linear_combination hr

theorem publicBatchWrapper86_f9518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 63) = a (.wire 55 23) * a (.virt 10679) := by
  have c30948 := (publicBatchWrapper86_copies967 a h).2.2.2.2.1
  have c30949 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.1
  have c30950 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.1
  have e_493_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_15
  simp only [← c30948, ← c30949, ← c30950] at e_493_15
  have hr := e_493_15
  linear_combination hr

theorem publicBatchWrapper86_f9519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 67) = a (.wire 55 23) * a (.virt 10681) := by
  have c30951 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.1
  have c30952 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.1
  have c30953 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.1
  have e_493_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_16
  simp only [← c30951, ← c30952, ← c30953] at e_493_16
  have hr := e_493_16
  linear_combination hr

theorem publicBatchWrapper86_f9520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 71) = a (.wire 55 23) * a (.virt 10682) := by
  have c30954 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30955 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30956 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_17
  simp only [← c30954, ← c30955, ← c30956] at e_493_17
  have hr := e_493_17
  linear_combination hr

theorem publicBatchWrapper86_f9521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 75) = a (.wire 55 23) * a (.virt 10683) := by
  have c30957 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30958 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30959 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_18
  simp only [← c30957, ← c30958, ← c30959] at e_493_18
  have hr := e_493_18
  linear_combination hr

theorem publicBatchWrapper86_f9522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 79) = a (.wire 55 23) * a (.virt 10684) := by
  have c30960 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30961 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30962 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_19
  simp only [← c30960, ← c30961, ← c30962] at e_493_19
  have hr := e_493_19
  linear_combination hr

theorem publicBatchWrapper86_f9523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 3) = a (.wire 55 23) * a (.virt 10686) := by
  have c30963 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30964 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30965 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_0
  simp only [← c30963, ← c30964, ← c30965] at e_494_0
  have hr := e_494_0
  linear_combination hr

theorem publicBatchWrapper86_f9524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 7) = a (.wire 55 23) * a (.virt 10687) := by
  have c30966 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30967 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30968 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_1
  simp only [← c30966, ← c30967, ← c30968] at e_494_1
  have hr := e_494_1
  linear_combination hr

theorem publicBatchWrapper86_f9525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 11) = a (.wire 55 23) * a (.virt 10688) := by
  have c30969 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30970 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30971 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_2
  simp only [← c30969, ← c30970, ← c30971] at e_494_2
  have hr := e_494_2
  linear_combination hr

theorem publicBatchWrapper86_f9526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 15) = a (.wire 55 23) * a (.virt 10689) := by
  have c30972 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30973 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30974 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_3
  simp only [← c30972, ← c30973, ← c30974] at e_494_3
  have hr := e_494_3
  linear_combination hr

theorem publicBatchWrapper86_f9527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 19) = a (.wire 55 23) * a (.virt 10691) := by
  have c30975 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30976 := (publicBatchWrapper86_copies968 a h).1
  have c30977 := (publicBatchWrapper86_copies968 a h).2.1
  have e_494_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_4
  simp only [← c30975, ← c30976, ← c30977] at e_494_4
  have hr := e_494_4
  linear_combination hr

theorem publicBatchWrapper86_f9528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 23) = a (.wire 55 23) * a (.virt 10692) := by
  have c30978 := (publicBatchWrapper86_copies968 a h).2.2.1
  have c30979 := (publicBatchWrapper86_copies968 a h).2.2.2.1
  have c30980 := (publicBatchWrapper86_copies968 a h).2.2.2.2.1
  have e_494_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_5
  simp only [← c30978, ← c30979, ← c30980] at e_494_5
  have hr := e_494_5
  linear_combination hr

theorem publicBatchWrapper86_f9529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 27) = a (.wire 55 23) * a (.virt 10693) := by
  have c30981 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.1
  have c30982 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.1
  have c30983 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.1
  have e_494_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_6
  simp only [← c30981, ← c30982, ← c30983] at e_494_6
  have hr := e_494_6
  linear_combination hr

theorem publicBatchWrapper86_f9530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 31) = a (.wire 55 23) * a (.virt 10694) := by
  have c30984 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.1
  have c30985 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.1
  have c30986 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_494_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_7
  simp only [← c30984, ← c30985, ← c30986] at e_494_7
  have hr := e_494_7
  linear_combination hr

theorem publicBatchWrapper86_f9531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 35) = a (.wire 55 23) * a (.virt 10696) := by
  have c30987 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30988 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30989 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_8
  simp only [← c30987, ← c30988, ← c30989] at e_494_8
  have hr := e_494_8
  linear_combination hr

theorem publicBatchWrapper86_f9532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 39) = a (.wire 55 23) * a (.virt 10697) := by
  have c30990 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30991 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30992 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_9
  simp only [← c30990, ← c30991, ← c30992] at e_494_9
  have hr := e_494_9
  linear_combination hr

theorem publicBatchWrapper86_f9533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 43) = a (.wire 55 23) * a (.virt 10698) := by
  have c30993 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30994 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30995 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_10
  simp only [← c30993, ← c30994, ← c30995] at e_494_10
  have hr := e_494_10
  linear_combination hr

theorem publicBatchWrapper86_f9534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 47) = a (.wire 55 23) * a (.virt 10699) := by
  have c30996 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30997 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30998 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_11
  simp only [← c30996, ← c30997, ← c30998] at e_494_11
  have hr := e_494_11
  linear_combination hr

theorem publicBatchWrapper86_f9535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 51) = a (.wire 55 23) * a (.virt 10701) := by
  have c30999 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31000 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31001 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_12
  simp only [← c30999, ← c31000, ← c31001] at e_494_12
  have hr := e_494_12
  linear_combination hr

theorem publicBatchWrapper86_f9536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 55) = a (.wire 55 23) * a (.virt 10702) := by
  have c31002 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31003 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31004 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_13
  simp only [← c31002, ← c31003, ← c31004] at e_494_13
  have hr := e_494_13
  linear_combination hr

theorem publicBatchWrapper86_f9537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 59) = a (.wire 55 23) * a (.virt 10703) := by
  have c31005 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31006 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31007 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_494_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_14
  simp only [← c31005, ← c31006, ← c31007] at e_494_14
  have hr := e_494_14
  linear_combination hr

theorem publicBatchWrapper86_f9538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 63) = a (.wire 55 23) * a (.virt 10704) := by
  have c31008 := (publicBatchWrapper86_copies969 a h).1
  have c31009 := (publicBatchWrapper86_copies969 a h).2.1
  have c31010 := (publicBatchWrapper86_copies969 a h).2.2.1
  have e_494_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_15
  simp only [← c31008, ← c31009, ← c31010] at e_494_15
  have hr := e_494_15
  linear_combination hr

theorem publicBatchWrapper86_f9539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 67) = a (.wire 55 23) * a (.virt 10706) := by
  have c31011 := (publicBatchWrapper86_copies969 a h).2.2.2.1
  have c31012 := (publicBatchWrapper86_copies969 a h).2.2.2.2.1
  have c31013 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.1
  have e_494_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_16
  simp only [← c31011, ← c31012, ← c31013] at e_494_16
  have hr := e_494_16
  linear_combination hr

theorem publicBatchWrapper86_f9540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 71) = a (.wire 55 23) * a (.virt 10707) := by
  have c31014 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.1
  have c31015 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.1
  have c31016 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.1
  have e_494_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_17
  simp only [← c31014, ← c31015, ← c31016] at e_494_17
  have hr := e_494_17
  linear_combination hr

theorem publicBatchWrapper86_f9541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 75) = a (.wire 55 23) * a (.virt 10708) := by
  have c31017 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.1
  have c31018 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31019 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_18
  simp only [← c31017, ← c31018, ← c31019] at e_494_18
  have hr := e_494_18
  linear_combination hr

theorem publicBatchWrapper86_f9542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 79) = a (.wire 55 23) * a (.virt 10709) := by
  have c31020 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31021 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31022 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_19
  simp only [← c31020, ← c31021, ← c31022] at e_494_19
  have hr := e_494_19
  linear_combination hr

theorem publicBatchWrapper86_f9543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 3) = a (.wire 55 23) * a (.virt 10711) := by
  have c31023 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31024 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31025 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_0
  simp only [← c31023, ← c31024, ← c31025] at e_495_0
  have hr := e_495_0
  linear_combination hr

theorem publicBatchWrapper86_f9544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 7) = a (.wire 55 23) * a (.virt 10712) := by
  have c31026 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31027 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31028 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_1
  simp only [← c31026, ← c31027, ← c31028] at e_495_1
  have hr := e_495_1
  linear_combination hr

theorem publicBatchWrapper86_f9545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 11) = a (.wire 55 23) * a (.virt 10713) := by
  have c31029 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31030 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31031 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_2
  simp only [← c31029, ← c31030, ← c31031] at e_495_2
  have hr := e_495_2
  linear_combination hr

theorem publicBatchWrapper86_f9546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 15) = a (.wire 55 23) * a (.virt 10714) := by
  have c31032 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31033 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31034 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_3
  simp only [← c31032, ← c31033, ← c31034] at e_495_3
  have hr := e_495_3
  linear_combination hr

theorem publicBatchWrapper86_f9547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 19) = a (.wire 55 23) * a (.virt 10716) := by
  have c31035 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31036 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31037 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_4
  simp only [← c31035, ← c31036, ← c31037] at e_495_4
  have hr := e_495_4
  linear_combination hr

theorem publicBatchWrapper86_f9548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 23) = a (.wire 55 23) * a (.virt 10717) := by
  have c31038 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31039 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31040 := (publicBatchWrapper86_copies970 a h).1
  have e_495_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_5
  simp only [← c31038, ← c31039, ← c31040] at e_495_5
  have hr := e_495_5
  linear_combination hr

theorem publicBatchWrapper86_f9549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 27) = a (.wire 55 23) * a (.virt 10718) := by
  have c31041 := (publicBatchWrapper86_copies970 a h).2.1
  have c31042 := (publicBatchWrapper86_copies970 a h).2.2.1
  have c31043 := (publicBatchWrapper86_copies970 a h).2.2.2.1
  have e_495_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_6
  simp only [← c31041, ← c31042, ← c31043] at e_495_6
  have hr := e_495_6
  linear_combination hr

theorem publicBatchWrapper86_f9550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 31) = a (.wire 55 23) * a (.virt 10719) := by
  have c31044 := (publicBatchWrapper86_copies970 a h).2.2.2.2.1
  have c31045 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.1
  have c31046 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.1
  have e_495_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_7
  simp only [← c31044, ← c31045, ← c31046] at e_495_7
  have hr := e_495_7
  linear_combination hr

theorem publicBatchWrapper86_f9551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 35) = a (.wire 55 23) * a (.virt 10721) := by
  have c31047 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.1
  have c31048 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.1
  have c31049 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.1
  have e_495_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_8
  simp only [← c31047, ← c31048, ← c31049] at e_495_8
  have hr := e_495_8
  linear_combination hr

theorem publicBatchWrapper86_f9552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 39) = a (.wire 55 23) * a (.virt 10722) := by
  have c31050 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31051 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31052 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_9
  simp only [← c31050, ← c31051, ← c31052] at e_495_9
  have hr := e_495_9
  linear_combination hr

theorem publicBatchWrapper86_f9553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 43) = a (.wire 55 23) * a (.virt 10723) := by
  have c31053 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31054 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31055 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_10
  simp only [← c31053, ← c31054, ← c31055] at e_495_10
  have hr := e_495_10
  linear_combination hr

theorem publicBatchWrapper86_f9554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 47) = a (.wire 55 23) * a (.virt 10724) := by
  have c31056 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31057 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31058 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_11
  simp only [← c31056, ← c31057, ← c31058] at e_495_11
  have hr := e_495_11
  linear_combination hr

theorem publicBatchWrapper86_f9555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 51) = a (.wire 55 23) * a (.virt 10726) := by
  have c31059 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31060 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31061 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_12
  simp only [← c31059, ← c31060, ← c31061] at e_495_12
  have hr := e_495_12
  linear_combination hr

theorem publicBatchWrapper86_f9556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 55) = a (.wire 55 23) * a (.virt 10727) := by
  have c31062 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31063 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31064 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_13
  simp only [← c31062, ← c31063, ← c31064] at e_495_13
  have hr := e_495_13
  linear_combination hr

theorem publicBatchWrapper86_f9557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 59) = a (.wire 55 23) * a (.virt 10728) := by
  have c31065 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31066 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31067 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_14
  simp only [← c31065, ← c31066, ← c31067] at e_495_14
  have hr := e_495_14
  linear_combination hr

theorem publicBatchWrapper86_f9558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 63) = a (.wire 55 23) * a (.virt 10729) := by
  have c31068 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31069 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31070 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_15
  simp only [← c31068, ← c31069, ← c31070] at e_495_15
  have hr := e_495_15
  linear_combination hr

theorem publicBatchWrapper86_f9559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 67) = a (.wire 55 23) * a (.virt 10731) := by
  have c31071 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31072 := (publicBatchWrapper86_copies971 a h).1
  have c31073 := (publicBatchWrapper86_copies971 a h).2.1
  have e_495_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_16
  simp only [← c31071, ← c31072, ← c31073] at e_495_16
  have hr := e_495_16
  linear_combination hr

theorem publicBatchWrapper86_f9560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 71) = a (.wire 55 23) * a (.virt 10732) := by
  have c31074 := (publicBatchWrapper86_copies971 a h).2.2.1
  have c31075 := (publicBatchWrapper86_copies971 a h).2.2.2.1
  have c31076 := (publicBatchWrapper86_copies971 a h).2.2.2.2.1
  have e_495_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_17
  simp only [← c31074, ← c31075, ← c31076] at e_495_17
  have hr := e_495_17
  linear_combination hr

theorem publicBatchWrapper86_f9561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 75) = a (.wire 55 23) * a (.virt 10733) := by
  have c31077 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.1
  have c31078 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.1
  have c31079 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.1
  have e_495_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_18
  simp only [← c31077, ← c31078, ← c31079] at e_495_18
  have hr := e_495_18
  linear_combination hr

theorem publicBatchWrapper86_f9562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 79) = a (.wire 55 23) * a (.virt 10734) := by
  have c31080 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.1
  have c31081 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.1
  have c31082 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_495_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_19
  simp only [← c31080, ← c31081, ← c31082] at e_495_19
  have hr := e_495_19
  linear_combination hr

theorem publicBatchWrapper86_f9563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 3) = a (.wire 55 23) * a (.virt 10736) := by
  have c31083 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31084 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31085 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_0
  simp only [← c31083, ← c31084, ← c31085] at e_496_0
  have hr := e_496_0
  linear_combination hr

theorem publicBatchWrapper86_f9564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 7) = a (.wire 55 23) * a (.virt 10737) := by
  have c31086 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31087 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31088 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_1
  simp only [← c31086, ← c31087, ← c31088] at e_496_1
  have hr := e_496_1
  linear_combination hr

theorem publicBatchWrapper86_f9565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 11) = a (.wire 55 23) * a (.virt 10738) := by
  have c31089 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31090 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31091 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_2
  simp only [← c31089, ← c31090, ← c31091] at e_496_2
  have hr := e_496_2
  linear_combination hr

theorem publicBatchWrapper86_f9566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 15) = a (.wire 55 23) * a (.virt 10739) := by
  have c31092 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31093 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31094 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_3
  simp only [← c31092, ← c31093, ← c31094] at e_496_3
  have hr := e_496_3
  linear_combination hr

theorem publicBatchWrapper86_f9567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 19) = a (.wire 55 23) * a (.virt 10741) := by
  have c31095 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31096 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31097 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_4
  simp only [← c31095, ← c31096, ← c31097] at e_496_4
  have hr := e_496_4
  linear_combination hr

theorem publicBatchWrapper86_f9568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 23) = a (.wire 55 23) * a (.virt 10742) := by
  have c31098 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31099 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31100 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_5
  simp only [← c31098, ← c31099, ← c31100] at e_496_5
  have hr := e_496_5
  linear_combination hr

theorem publicBatchWrapper86_f9569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 27) = a (.wire 55 23) * a (.virt 10743) := by
  have c31101 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31102 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31103 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_496_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_6
  simp only [← c31101, ← c31102, ← c31103] at e_496_6
  have hr := e_496_6
  linear_combination hr

theorem publicBatchWrapper86_f9570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 31) = a (.wire 55 23) * a (.virt 10744) := by
  have c31104 := (publicBatchWrapper86_copies972 a h).1
  have c31105 := (publicBatchWrapper86_copies972 a h).2.1
  have c31106 := (publicBatchWrapper86_copies972 a h).2.2.1
  have e_496_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_7
  simp only [← c31104, ← c31105, ← c31106] at e_496_7
  have hr := e_496_7
  linear_combination hr

theorem publicBatchWrapper86_f9571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 35) = a (.wire 55 23) * a (.virt 10746) := by
  have c31107 := (publicBatchWrapper86_copies972 a h).2.2.2.1
  have c31108 := (publicBatchWrapper86_copies972 a h).2.2.2.2.1
  have c31109 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.1
  have e_496_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_8
  simp only [← c31107, ← c31108, ← c31109] at e_496_8
  have hr := e_496_8
  linear_combination hr

theorem publicBatchWrapper86_f9572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 39) = a (.wire 55 23) * a (.virt 10747) := by
  have c31110 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.1
  have c31111 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.1
  have c31112 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.1
  have e_496_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_9
  simp only [← c31110, ← c31111, ← c31112] at e_496_9
  have hr := e_496_9
  linear_combination hr

theorem publicBatchWrapper86_f9573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 43) = a (.wire 55 23) * a (.virt 10748) := by
  have c31113 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.1
  have c31114 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31115 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_10
  simp only [← c31113, ← c31114, ← c31115] at e_496_10
  have hr := e_496_10
  linear_combination hr

theorem publicBatchWrapper86_f9574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 47) = a (.wire 55 23) * a (.virt 10749) := by
  have c31116 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31117 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31118 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_11
  simp only [← c31116, ← c31117, ← c31118] at e_496_11
  have hr := e_496_11
  linear_combination hr

theorem publicBatchWrapper86_f9575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 51) = a (.wire 55 23) * a (.virt 10751) := by
  have c31119 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31120 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31121 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_12
  simp only [← c31119, ← c31120, ← c31121] at e_496_12
  have hr := e_496_12
  linear_combination hr

theorem publicBatchWrapper86_f9576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 55) = a (.wire 55 23) * a (.virt 10752) := by
  have c31122 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31123 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31124 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_13
  simp only [← c31122, ← c31123, ← c31124] at e_496_13
  have hr := e_496_13
  linear_combination hr

theorem publicBatchWrapper86_f9577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 59) = a (.wire 55 23) * a (.virt 10753) := by
  have c31125 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31126 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31127 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_14
  simp only [← c31125, ← c31126, ← c31127] at e_496_14
  have hr := e_496_14
  linear_combination hr

theorem publicBatchWrapper86_f9578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 63) = a (.wire 55 23) * a (.virt 10754) := by
  have c31128 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31129 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31130 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_15
  simp only [← c31128, ← c31129, ← c31130] at e_496_15
  have hr := e_496_15
  linear_combination hr

theorem publicBatchWrapper86_f9579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 67) = a (.wire 55 23) * a (.virt 10756) := by
  have c31131 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31132 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31133 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_16
  simp only [← c31131, ← c31132, ← c31133] at e_496_16
  have hr := e_496_16
  linear_combination hr

theorem publicBatchWrapper86_f9580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 71) = a (.wire 55 23) * a (.virt 10757) := by
  have c31134 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31135 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31136 := (publicBatchWrapper86_copies973 a h).1
  have e_496_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_17
  simp only [← c31134, ← c31135, ← c31136] at e_496_17
  have hr := e_496_17
  linear_combination hr

theorem publicBatchWrapper86_f9581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 75) = a (.wire 55 23) * a (.virt 10758) := by
  have c31137 := (publicBatchWrapper86_copies973 a h).2.1
  have c31138 := (publicBatchWrapper86_copies973 a h).2.2.1
  have c31139 := (publicBatchWrapper86_copies973 a h).2.2.2.1
  have e_496_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_18
  simp only [← c31137, ← c31138, ← c31139] at e_496_18
  have hr := e_496_18
  linear_combination hr

theorem publicBatchWrapper86_f9582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 79) = a (.wire 55 23) * a (.virt 10759) := by
  have c31140 := (publicBatchWrapper86_copies973 a h).2.2.2.2.1
  have c31141 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.1
  have c31142 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.1
  have e_496_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_19
  simp only [← c31140, ← c31141, ← c31142] at e_496_19
  have hr := e_496_19
  linear_combination hr

theorem publicBatchWrapper86_f9583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 3) = a (.wire 55 23) * a (.virt 10761) := by
  have c31143 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.1
  have c31144 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.1
  have c31145 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.1
  have e_497_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_0
  simp only [← c31143, ← c31144, ← c31145] at e_497_0
  have hr := e_497_0
  linear_combination hr

theorem publicBatchWrapper86_f9584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 7) = a (.wire 55 23) * a (.virt 10762) := by
  have c31146 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31147 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31148 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_1
  simp only [← c31146, ← c31147, ← c31148] at e_497_1
  have hr := e_497_1
  linear_combination hr

theorem publicBatchWrapper86_f9585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 11) = a (.wire 55 23) * a (.virt 10763) := by
  have c31149 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31150 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31151 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_2
  simp only [← c31149, ← c31150, ← c31151] at e_497_2
  have hr := e_497_2
  linear_combination hr

theorem publicBatchWrapper86_f9586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 15) = a (.wire 55 23) * a (.virt 10764) := by
  have c31152 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31153 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31154 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_3
  simp only [← c31152, ← c31153, ← c31154] at e_497_3
  have hr := e_497_3
  linear_combination hr

theorem publicBatchWrapper86_f9587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 19) = a (.wire 55 23) * a (.virt 10766) := by
  have c31155 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31156 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31157 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_4
  simp only [← c31155, ← c31156, ← c31157] at e_497_4
  have hr := e_497_4
  linear_combination hr

theorem publicBatchWrapper86_f9588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 23) = a (.wire 55 23) * a (.virt 10767) := by
  have c31158 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31159 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31160 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_5
  simp only [← c31158, ← c31159, ← c31160] at e_497_5
  have hr := e_497_5
  linear_combination hr

theorem publicBatchWrapper86_f9589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 27) = a (.wire 55 23) * a (.virt 10768) := by
  have c31161 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31162 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31163 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_6
  simp only [← c31161, ← c31162, ← c31163] at e_497_6
  have hr := e_497_6
  linear_combination hr

theorem publicBatchWrapper86_f9590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 31) = a (.wire 55 23) * a (.virt 10769) := by
  have c31164 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31165 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31166 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_7
  simp only [← c31164, ← c31165, ← c31166] at e_497_7
  have hr := e_497_7
  linear_combination hr

theorem publicBatchWrapper86_f9591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 35) = a (.wire 55 59) * a (.virt 10811) := by
  have c31167 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31168 := (publicBatchWrapper86_copies974 a h).1
  have c31169 := (publicBatchWrapper86_copies974 a h).2.1
  have e_497_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_8
  simp only [← c31167, ← c31168, ← c31169] at e_497_8
  have hr := e_497_8
  linear_combination hr

theorem publicBatchWrapper86_f9592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 39) = a (.wire 55 59) * a (.virt 10812) := by
  have c31170 := (publicBatchWrapper86_copies974 a h).2.2.1
  have c31171 := (publicBatchWrapper86_copies974 a h).2.2.2.1
  have c31172 := (publicBatchWrapper86_copies974 a h).2.2.2.2.1
  have e_497_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_9
  simp only [← c31170, ← c31171, ← c31172] at e_497_9
  have hr := e_497_9
  linear_combination hr

theorem publicBatchWrapper86_f9593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 43) = a (.wire 55 59) * a (.virt 10813) := by
  have c31173 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.1
  have c31174 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.1
  have c31175 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.1
  have e_497_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_10
  simp only [← c31173, ← c31174, ← c31175] at e_497_10
  have hr := e_497_10
  linear_combination hr

theorem publicBatchWrapper86_f9594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 47) = a (.wire 55 59) * a (.virt 10814) := by
  have c31176 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.1
  have c31177 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.1
  have c31178 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_497_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_11
  simp only [← c31176, ← c31177, ← c31178] at e_497_11
  have hr := e_497_11
  linear_combination hr

theorem publicBatchWrapper86_f9595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 51) = a (.wire 55 59) * a (.virt 10816) := by
  have c31179 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31180 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31181 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_12
  simp only [← c31179, ← c31180, ← c31181] at e_497_12
  have hr := e_497_12
  linear_combination hr

theorem publicBatchWrapper86_f9596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 55) = a (.wire 55 59) * a (.virt 10817) := by
  have c31182 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31183 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31184 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_13
  simp only [← c31182, ← c31183, ← c31184] at e_497_13
  have hr := e_497_13
  linear_combination hr

theorem publicBatchWrapper86_f9597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 59) = a (.wire 55 59) * a (.virt 10818) := by
  have c31185 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31186 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31187 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_14
  simp only [← c31185, ← c31186, ← c31187] at e_497_14
  have hr := e_497_14
  linear_combination hr

theorem publicBatchWrapper86_f9598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 63) = a (.wire 55 59) * a (.virt 10819) := by
  have c31188 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31189 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31190 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_15
  simp only [← c31188, ← c31189, ← c31190] at e_497_15
  have hr := e_497_15
  linear_combination hr

theorem publicBatchWrapper86_f9599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 67) = a (.wire 55 59) * a (.virt 10821) := by
  have c31191 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31192 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31193 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_16
  simp only [← c31191, ← c31192, ← c31193] at e_497_16
  have hr := e_497_16
  linear_combination hr

theorem publicBatchWrapper86_f9600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 71) = a (.wire 55 59) * a (.virt 10822) := by
  have c31194 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31195 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31196 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_17
  simp only [← c31194, ← c31195, ← c31196] at e_497_17
  have hr := e_497_17
  linear_combination hr

theorem publicBatchWrapper86_f9601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 75) = a (.wire 55 59) * a (.virt 10823) := by
  have c31197 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31198 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31199 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_497_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_18
  simp only [← c31197, ← c31198, ← c31199] at e_497_18
  have hr := e_497_18
  linear_combination hr

theorem publicBatchWrapper86_f9602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 79) = a (.wire 55 59) * a (.virt 10824) := by
  have c31200 := (publicBatchWrapper86_copies975 a h).1
  have c31201 := (publicBatchWrapper86_copies975 a h).2.1
  have c31202 := (publicBatchWrapper86_copies975 a h).2.2.1
  have e_497_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_19
  simp only [← c31200, ← c31201, ← c31202] at e_497_19
  have hr := e_497_19
  linear_combination hr

theorem publicBatchWrapper86_f9603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 3) = a (.wire 55 59) * a (.virt 10826) := by
  have c31203 := (publicBatchWrapper86_copies975 a h).2.2.2.1
  have c31204 := (publicBatchWrapper86_copies975 a h).2.2.2.2.1
  have c31205 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.1
  have e_498_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_0
  simp only [← c31203, ← c31204, ← c31205] at e_498_0
  have hr := e_498_0
  linear_combination hr

theorem publicBatchWrapper86_f9604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 7) = a (.wire 55 59) * a (.virt 10827) := by
  have c31206 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.1
  have c31207 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.1
  have c31208 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.1
  have e_498_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_1
  simp only [← c31206, ← c31207, ← c31208] at e_498_1
  have hr := e_498_1
  linear_combination hr

theorem publicBatchWrapper86_f9605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 11) = a (.wire 55 59) * a (.virt 10828) := by
  have c31209 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.1
  have c31210 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31211 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_2
  simp only [← c31209, ← c31210, ← c31211] at e_498_2
  have hr := e_498_2
  linear_combination hr

theorem publicBatchWrapper86_f9606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 15) = a (.wire 55 59) * a (.virt 10829) := by
  have c31212 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31213 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31214 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_3
  simp only [← c31212, ← c31213, ← c31214] at e_498_3
  have hr := e_498_3
  linear_combination hr

theorem publicBatchWrapper86_f9607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 19) = a (.wire 55 59) * a (.virt 10831) := by
  have c31215 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31216 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31217 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_4
  simp only [← c31215, ← c31216, ← c31217] at e_498_4
  have hr := e_498_4
  linear_combination hr

theorem publicBatchWrapper86_f9608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 23) = a (.wire 55 59) * a (.virt 10832) := by
  have c31218 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31219 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31220 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_5
  simp only [← c31218, ← c31219, ← c31220] at e_498_5
  have hr := e_498_5
  linear_combination hr

theorem publicBatchWrapper86_f9609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 27) = a (.wire 55 59) * a (.virt 10833) := by
  have c31221 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31222 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31223 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_6
  simp only [← c31221, ← c31222, ← c31223] at e_498_6
  have hr := e_498_6
  linear_combination hr

theorem publicBatchWrapper86_f9610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 31) = a (.wire 55 59) * a (.virt 10834) := by
  have c31224 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31225 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31226 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_7
  simp only [← c31224, ← c31225, ← c31226] at e_498_7
  have hr := e_498_7
  linear_combination hr

theorem publicBatchWrapper86_f9611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 35) = a (.wire 55 59) * a (.virt 10836) := by
  have c31227 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31228 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31229 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_8
  simp only [← c31227, ← c31228, ← c31229] at e_498_8
  have hr := e_498_8
  linear_combination hr

theorem publicBatchWrapper86_f9612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 39) = a (.wire 55 59) * a (.virt 10837) := by
  have c31230 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31231 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31232 := (publicBatchWrapper86_copies976 a h).1
  have e_498_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_9
  simp only [← c31230, ← c31231, ← c31232] at e_498_9
  have hr := e_498_9
  linear_combination hr

theorem publicBatchWrapper86_f9613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 43) = a (.wire 55 59) * a (.virt 10838) := by
  have c31233 := (publicBatchWrapper86_copies976 a h).2.1
  have c31234 := (publicBatchWrapper86_copies976 a h).2.2.1
  have c31235 := (publicBatchWrapper86_copies976 a h).2.2.2.1
  have e_498_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_10
  simp only [← c31233, ← c31234, ← c31235] at e_498_10
  have hr := e_498_10
  linear_combination hr

theorem publicBatchWrapper86_f9614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 47) = a (.wire 55 59) * a (.virt 10839) := by
  have c31236 := (publicBatchWrapper86_copies976 a h).2.2.2.2.1
  have c31237 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.1
  have c31238 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.1
  have e_498_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_11
  simp only [← c31236, ← c31237, ← c31238] at e_498_11
  have hr := e_498_11
  linear_combination hr

theorem publicBatchWrapper86_f9615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 51) = a (.wire 55 59) * a (.virt 10841) := by
  have c31239 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.1
  have c31240 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.1
  have c31241 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.1
  have e_498_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_12
  simp only [← c31239, ← c31240, ← c31241] at e_498_12
  have hr := e_498_12
  linear_combination hr

theorem publicBatchWrapper86_f9616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 55) = a (.wire 55 59) * a (.virt 10842) := by
  have c31242 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31243 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31244 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_13
  simp only [← c31242, ← c31243, ← c31244] at e_498_13
  have hr := e_498_13
  linear_combination hr

theorem publicBatchWrapper86_f9617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 59) = a (.wire 55 59) * a (.virt 10843) := by
  have c31245 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31246 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31247 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_14
  simp only [← c31245, ← c31246, ← c31247] at e_498_14
  have hr := e_498_14
  linear_combination hr

theorem publicBatchWrapper86_f9618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 63) = a (.wire 55 59) * a (.virt 10844) := by
  have c31248 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31249 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31250 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_15
  simp only [← c31248, ← c31249, ← c31250] at e_498_15
  have hr := e_498_15
  linear_combination hr

theorem publicBatchWrapper86_f9619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 67) = a (.wire 55 59) * a (.virt 10846) := by
  have c31251 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31252 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31253 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_16
  simp only [← c31251, ← c31252, ← c31253] at e_498_16
  have hr := e_498_16
  linear_combination hr

theorem publicBatchWrapper86_f9620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 71) = a (.wire 55 59) * a (.virt 10847) := by
  have c31254 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31255 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31256 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_17
  simp only [← c31254, ← c31255, ← c31256] at e_498_17
  have hr := e_498_17
  linear_combination hr

theorem publicBatchWrapper86_f9621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 75) = a (.wire 55 59) * a (.virt 10848) := by
  have c31257 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31258 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31259 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_18
  simp only [← c31257, ← c31258, ← c31259] at e_498_18
  have hr := e_498_18
  linear_combination hr

theorem publicBatchWrapper86_f9622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 79) = a (.wire 55 59) * a (.virt 10849) := by
  have c31260 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31261 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31262 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_19
  simp only [← c31260, ← c31261, ← c31262] at e_498_19
  have hr := e_498_19
  linear_combination hr

theorem publicBatchWrapper86_f9623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 3) = a (.wire 55 59) * a (.virt 10851) := by
  have c31263 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31264 := (publicBatchWrapper86_copies977 a h).1
  have c31265 := (publicBatchWrapper86_copies977 a h).2.1
  have e_499_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_0
  simp only [← c31263, ← c31264, ← c31265] at e_499_0
  have hr := e_499_0
  linear_combination hr

theorem publicBatchWrapper86_f9624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 7) = a (.wire 55 59) * a (.virt 10852) := by
  have c31266 := (publicBatchWrapper86_copies977 a h).2.2.1
  have c31267 := (publicBatchWrapper86_copies977 a h).2.2.2.1
  have c31268 := (publicBatchWrapper86_copies977 a h).2.2.2.2.1
  have e_499_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_1
  simp only [← c31266, ← c31267, ← c31268] at e_499_1
  have hr := e_499_1
  linear_combination hr

theorem publicBatchWrapper86_f9625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 11) = a (.wire 55 59) * a (.virt 10853) := by
  have c31269 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.1
  have c31270 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.1
  have c31271 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.1
  have e_499_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_2
  simp only [← c31269, ← c31270, ← c31271] at e_499_2
  have hr := e_499_2
  linear_combination hr

theorem publicBatchWrapper86_f9626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 15) = a (.wire 55 59) * a (.virt 10854) := by
  have c31272 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.1
  have c31273 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.1
  have c31274 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_499_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_3
  simp only [← c31272, ← c31273, ← c31274] at e_499_3
  have hr := e_499_3
  linear_combination hr

theorem publicBatchWrapper86_f9627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 19) = a (.wire 55 59) * a (.virt 10856) := by
  have c31275 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31276 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31277 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_4
  simp only [← c31275, ← c31276, ← c31277] at e_499_4
  have hr := e_499_4
  linear_combination hr

theorem publicBatchWrapper86_f9628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 23) = a (.wire 55 59) * a (.virt 10857) := by
  have c31278 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31279 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31280 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_5
  simp only [← c31278, ← c31279, ← c31280] at e_499_5
  have hr := e_499_5
  linear_combination hr

theorem publicBatchWrapper86_f9629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 27) = a (.wire 55 59) * a (.virt 10858) := by
  have c31281 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31282 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31283 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_6
  simp only [← c31281, ← c31282, ← c31283] at e_499_6
  have hr := e_499_6
  linear_combination hr

theorem publicBatchWrapper86_f9630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 31) = a (.wire 55 59) * a (.virt 10859) := by
  have c31284 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31285 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31286 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_7
  simp only [← c31284, ← c31285, ← c31286] at e_499_7
  have hr := e_499_7
  linear_combination hr

theorem publicBatchWrapper86_f9631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 35) = a (.wire 55 59) * a (.virt 10861) := by
  have c31287 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31288 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31289 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_8
  simp only [← c31287, ← c31288, ← c31289] at e_499_8
  have hr := e_499_8
  linear_combination hr

theorem publicBatchWrapper86_f9632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 39) = a (.wire 55 59) * a (.virt 10862) := by
  have c31290 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31291 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31292 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_9
  simp only [← c31290, ← c31291, ← c31292] at e_499_9
  have hr := e_499_9
  linear_combination hr

theorem publicBatchWrapper86_f9633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 43) = a (.wire 55 59) * a (.virt 10863) := by
  have c31293 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31294 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31295 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_499_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_10
  simp only [← c31293, ← c31294, ← c31295] at e_499_10
  have hr := e_499_10
  linear_combination hr

theorem publicBatchWrapper86_f9634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 47) = a (.wire 55 59) * a (.virt 10864) := by
  have c31296 := (publicBatchWrapper86_copies978 a h).1
  have c31297 := (publicBatchWrapper86_copies978 a h).2.1
  have c31298 := (publicBatchWrapper86_copies978 a h).2.2.1
  have e_499_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_11
  simp only [← c31296, ← c31297, ← c31298] at e_499_11
  have hr := e_499_11
  linear_combination hr

theorem publicBatchWrapper86_f9635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 51) = a (.wire 55 59) * a (.virt 10866) := by
  have c31299 := (publicBatchWrapper86_copies978 a h).2.2.2.1
  have c31300 := (publicBatchWrapper86_copies978 a h).2.2.2.2.1
  have c31301 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.1
  have e_499_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_12
  simp only [← c31299, ← c31300, ← c31301] at e_499_12
  have hr := e_499_12
  linear_combination hr

theorem publicBatchWrapper86_f9636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 55) = a (.wire 55 59) * a (.virt 10867) := by
  have c31302 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.1
  have c31303 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.1
  have c31304 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.1
  have e_499_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_13
  simp only [← c31302, ← c31303, ← c31304] at e_499_13
  have hr := e_499_13
  linear_combination hr

theorem publicBatchWrapper86_f9637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 59) = a (.wire 55 59) * a (.virt 10868) := by
  have c31305 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.1
  have c31306 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31307 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_14
  simp only [← c31305, ← c31306, ← c31307] at e_499_14
  have hr := e_499_14
  linear_combination hr

theorem publicBatchWrapper86_f9638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 63) = a (.wire 55 59) * a (.virt 10869) := by
  have c31308 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31309 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31310 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_15
  simp only [← c31308, ← c31309, ← c31310] at e_499_15
  have hr := e_499_15
  linear_combination hr

theorem publicBatchWrapper86_f9639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 67) = a (.wire 55 59) * a (.virt 10871) := by
  have c31311 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31312 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31313 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_16
  simp only [← c31311, ← c31312, ← c31313] at e_499_16
  have hr := e_499_16
  linear_combination hr

theorem publicBatchWrapper86_f9640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 71) = a (.wire 55 59) * a (.virt 10872) := by
  have c31314 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31315 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31316 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_17
  simp only [← c31314, ← c31315, ← c31316] at e_499_17
  have hr := e_499_17
  linear_combination hr

theorem publicBatchWrapper86_f9641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 75) = a (.wire 55 59) * a (.virt 10873) := by
  have c31317 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31318 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31319 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_18
  simp only [← c31317, ← c31318, ← c31319] at e_499_18
  have hr := e_499_18
  linear_combination hr

theorem publicBatchWrapper86_f9642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 79) = a (.wire 55 59) * a (.virt 10874) := by
  have c31320 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31321 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31322 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_19
  simp only [← c31320, ← c31321, ← c31322] at e_499_19
  have hr := e_499_19
  linear_combination hr

theorem publicBatchWrapper86_f9643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 3) = a (.wire 55 59) * a (.virt 10876) := by
  have c31323 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31324 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31325 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_0
  simp only [← c31323, ← c31324, ← c31325] at e_500_0
  have hr := e_500_0
  linear_combination hr

theorem publicBatchWrapper86_f9644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 7) = a (.wire 55 59) * a (.virt 10877) := by
  have c31326 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31327 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31328 := (publicBatchWrapper86_copies979 a h).1
  have e_500_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_1
  simp only [← c31326, ← c31327, ← c31328] at e_500_1
  have hr := e_500_1
  linear_combination hr

theorem publicBatchWrapper86_f9645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 11) = a (.wire 55 59) * a (.virt 10878) := by
  have c31329 := (publicBatchWrapper86_copies979 a h).2.1
  have c31330 := (publicBatchWrapper86_copies979 a h).2.2.1
  have c31331 := (publicBatchWrapper86_copies979 a h).2.2.2.1
  have e_500_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_2
  simp only [← c31329, ← c31330, ← c31331] at e_500_2
  have hr := e_500_2
  linear_combination hr

theorem publicBatchWrapper86_f9646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 15) = a (.wire 55 59) * a (.virt 10879) := by
  have c31332 := (publicBatchWrapper86_copies979 a h).2.2.2.2.1
  have c31333 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.1
  have c31334 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.1
  have e_500_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_3
  simp only [← c31332, ← c31333, ← c31334] at e_500_3
  have hr := e_500_3
  linear_combination hr

theorem publicBatchWrapper86_f9647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 19) = a (.wire 55 59) * a (.virt 10881) := by
  have c31335 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.1
  have c31336 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.1
  have c31337 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.1
  have e_500_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_4
  simp only [← c31335, ← c31336, ← c31337] at e_500_4
  have hr := e_500_4
  linear_combination hr

theorem publicBatchWrapper86_f9648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 23) = a (.wire 55 59) * a (.virt 10882) := by
  have c31338 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31339 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31340 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_5
  simp only [← c31338, ← c31339, ← c31340] at e_500_5
  have hr := e_500_5
  linear_combination hr

theorem publicBatchWrapper86_f9649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 27) = a (.wire 55 59) * a (.virt 10883) := by
  have c31341 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31342 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31343 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_6
  simp only [← c31341, ← c31342, ← c31343] at e_500_6
  have hr := e_500_6
  linear_combination hr

theorem publicBatchWrapper86_f9650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 31) = a (.wire 55 59) * a (.virt 10884) := by
  have c31344 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31345 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31346 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_7
  simp only [← c31344, ← c31345, ← c31346] at e_500_7
  have hr := e_500_7
  linear_combination hr

theorem publicBatchWrapper86_f9651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 35) = a (.wire 55 59) * a (.virt 10886) := by
  have c31347 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31348 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31349 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_8
  simp only [← c31347, ← c31348, ← c31349] at e_500_8
  have hr := e_500_8
  linear_combination hr

theorem publicBatchWrapper86_f9652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 39) = a (.wire 55 59) * a (.virt 10887) := by
  have c31350 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31351 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31352 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_9
  simp only [← c31350, ← c31351, ← c31352] at e_500_9
  have hr := e_500_9
  linear_combination hr

theorem publicBatchWrapper86_f9653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 43) = a (.wire 55 59) * a (.virt 10888) := by
  have c31353 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31354 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31355 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_10
  simp only [← c31353, ← c31354, ← c31355] at e_500_10
  have hr := e_500_10
  linear_combination hr

theorem publicBatchWrapper86_f9654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 47) = a (.wire 55 59) * a (.virt 10889) := by
  have c31356 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31357 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31358 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_11
  simp only [← c31356, ← c31357, ← c31358] at e_500_11
  have hr := e_500_11
  linear_combination hr

theorem publicBatchWrapper86_f9655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 51) = a (.wire 55 59) * a (.virt 10891) := by
  have c31359 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31360 := (publicBatchWrapper86_copies980 a h).1
  have c31361 := (publicBatchWrapper86_copies980 a h).2.1
  have e_500_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_12
  simp only [← c31359, ← c31360, ← c31361] at e_500_12
  have hr := e_500_12
  linear_combination hr

theorem publicBatchWrapper86_f9656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 55) = a (.wire 55 59) * a (.virt 10892) := by
  have c31362 := (publicBatchWrapper86_copies980 a h).2.2.1
  have c31363 := (publicBatchWrapper86_copies980 a h).2.2.2.1
  have c31364 := (publicBatchWrapper86_copies980 a h).2.2.2.2.1
  have e_500_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_13
  simp only [← c31362, ← c31363, ← c31364] at e_500_13
  have hr := e_500_13
  linear_combination hr

theorem publicBatchWrapper86_f9657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 59) = a (.wire 55 59) * a (.virt 10893) := by
  have c31365 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.1
  have c31366 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.1
  have c31367 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.1
  have e_500_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_14
  simp only [← c31365, ← c31366, ← c31367] at e_500_14
  have hr := e_500_14
  linear_combination hr

theorem publicBatchWrapper86_f9658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 63) = a (.wire 55 59) * a (.virt 10894) := by
  have c31368 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.1
  have c31369 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.1
  have c31370 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_500_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_15
  simp only [← c31368, ← c31369, ← c31370] at e_500_15
  have hr := e_500_15
  linear_combination hr

theorem publicBatchWrapper86_f9659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 67) = a (.wire 55 59) * a (.virt 10896) := by
  have c31371 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31372 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31373 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_16
  simp only [← c31371, ← c31372, ← c31373] at e_500_16
  have hr := e_500_16
  linear_combination hr

theorem publicBatchWrapper86_f9660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 71) = a (.wire 55 59) * a (.virt 10897) := by
  have c31374 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31375 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31376 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_17
  simp only [← c31374, ← c31375, ← c31376] at e_500_17
  have hr := e_500_17
  linear_combination hr

theorem publicBatchWrapper86_f9661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 75) = a (.wire 55 59) * a (.virt 10898) := by
  have c31377 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31378 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31379 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_18
  simp only [← c31377, ← c31378, ← c31379] at e_500_18
  have hr := e_500_18
  linear_combination hr

theorem publicBatchWrapper86_f9662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 79) = a (.wire 55 59) * a (.virt 10899) := by
  have c31380 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31381 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31382 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_19
  simp only [← c31380, ← c31381, ← c31382] at e_500_19
  have hr := e_500_19
  linear_combination hr

theorem publicBatchWrapper86_f9663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 3) = a (.wire 55 59) * a (.virt 10901) := by
  have c31383 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31384 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31385 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_0
  simp only [← c31383, ← c31384, ← c31385] at e_501_0
  have hr := e_501_0
  linear_combination hr

theorem publicBatchWrapper86_f9664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 7) = a (.wire 55 59) * a (.virt 10902) := by
  have c31386 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31387 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31388 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_1
  simp only [← c31386, ← c31387, ← c31388] at e_501_1
  have hr := e_501_1
  linear_combination hr

theorem publicBatchWrapper86_f9665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 11) = a (.wire 55 59) * a (.virt 10903) := by
  have c31389 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31390 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31391 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_501_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_2
  simp only [← c31389, ← c31390, ← c31391] at e_501_2
  have hr := e_501_2
  linear_combination hr

theorem publicBatchWrapper86_f9666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 15) = a (.wire 55 59) * a (.virt 10904) := by
  have c31392 := (publicBatchWrapper86_copies981 a h).1
  have c31393 := (publicBatchWrapper86_copies981 a h).2.1
  have c31394 := (publicBatchWrapper86_copies981 a h).2.2.1
  have e_501_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_3
  simp only [← c31392, ← c31393, ← c31394] at e_501_3
  have hr := e_501_3
  linear_combination hr

theorem publicBatchWrapper86_f9667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 19) = a (.wire 55 59) * a (.virt 10906) := by
  have c31395 := (publicBatchWrapper86_copies981 a h).2.2.2.1
  have c31396 := (publicBatchWrapper86_copies981 a h).2.2.2.2.1
  have c31397 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.1
  have e_501_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_4
  simp only [← c31395, ← c31396, ← c31397] at e_501_4
  have hr := e_501_4
  linear_combination hr

theorem publicBatchWrapper86_f9668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 23) = a (.wire 55 59) * a (.virt 10907) := by
  have c31398 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.1
  have c31399 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.1
  have c31400 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.1
  have e_501_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_5
  simp only [← c31398, ← c31399, ← c31400] at e_501_5
  have hr := e_501_5
  linear_combination hr

theorem publicBatchWrapper86_f9669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 27) = a (.wire 55 59) * a (.virt 10908) := by
  have c31401 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.1
  have c31402 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31403 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_6
  simp only [← c31401, ← c31402, ← c31403] at e_501_6
  have hr := e_501_6
  linear_combination hr

theorem publicBatchWrapper86_f9670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 31) = a (.wire 55 59) * a (.virt 10909) := by
  have c31404 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31405 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31406 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_7
  simp only [← c31404, ← c31405, ← c31406] at e_501_7
  have hr := e_501_7
  linear_combination hr

theorem publicBatchWrapper86_f9671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 35) = a (.wire 55 59) * a (.virt 10911) := by
  have c31407 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31408 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31409 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_8
  simp only [← c31407, ← c31408, ← c31409] at e_501_8
  have hr := e_501_8
  linear_combination hr

theorem publicBatchWrapper86_f9672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 39) = a (.wire 55 59) * a (.virt 10912) := by
  have c31410 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31411 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31412 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_9
  simp only [← c31410, ← c31411, ← c31412] at e_501_9
  have hr := e_501_9
  linear_combination hr

theorem publicBatchWrapper86_f9673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 43) = a (.wire 55 59) * a (.virt 10913) := by
  have c31413 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31414 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31415 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_10
  simp only [← c31413, ← c31414, ← c31415] at e_501_10
  have hr := e_501_10
  linear_combination hr

theorem publicBatchWrapper86_f9674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 47) = a (.wire 55 59) * a (.virt 10914) := by
  have c31416 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31417 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31418 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_11
  simp only [← c31416, ← c31417, ← c31418] at e_501_11
  have hr := e_501_11
  linear_combination hr

theorem publicBatchWrapper86_f9675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 51) = a (.wire 55 59) * a (.virt 10916) := by
  have c31419 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31420 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31421 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_12
  simp only [← c31419, ← c31420, ← c31421] at e_501_12
  have hr := e_501_12
  linear_combination hr

theorem publicBatchWrapper86_f9676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 55) = a (.wire 55 59) * a (.virt 10917) := by
  have c31422 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31423 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31424 := (publicBatchWrapper86_copies982 a h).1
  have e_501_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_13
  simp only [← c31422, ← c31423, ← c31424] at e_501_13
  have hr := e_501_13
  linear_combination hr

theorem publicBatchWrapper86_f9677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 59) = a (.wire 55 59) * a (.virt 10918) := by
  have c31425 := (publicBatchWrapper86_copies982 a h).2.1
  have c31426 := (publicBatchWrapper86_copies982 a h).2.2.1
  have c31427 := (publicBatchWrapper86_copies982 a h).2.2.2.1
  have e_501_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_14
  simp only [← c31425, ← c31426, ← c31427] at e_501_14
  have hr := e_501_14
  linear_combination hr

theorem publicBatchWrapper86_f9678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 63) = a (.wire 55 59) * a (.virt 10919) := by
  have c31428 := (publicBatchWrapper86_copies982 a h).2.2.2.2.1
  have c31429 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.1
  have c31430 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.1
  have e_501_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_15
  simp only [← c31428, ← c31429, ← c31430] at e_501_15
  have hr := e_501_15
  linear_combination hr

theorem publicBatchWrapper86_f9679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 67) = a (.wire 55 59) * a (.virt 10921) := by
  have c31431 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.1
  have c31432 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.1
  have c31433 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.1
  have e_501_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_16
  simp only [← c31431, ← c31432, ← c31433] at e_501_16
  have hr := e_501_16
  linear_combination hr

theorem publicBatchWrapper86_f9680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 71) = a (.wire 55 59) * a (.virt 10922) := by
  have c31434 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31435 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31436 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_17
  simp only [← c31434, ← c31435, ← c31436] at e_501_17
  have hr := e_501_17
  linear_combination hr

theorem publicBatchWrapper86_f9681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 75) = a (.wire 55 59) * a (.virt 10923) := by
  have c31437 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31438 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31439 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_18
  simp only [← c31437, ← c31438, ← c31439] at e_501_18
  have hr := e_501_18
  linear_combination hr

theorem publicBatchWrapper86_f9682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 79) = a (.wire 55 59) * a (.virt 10924) := by
  have c31440 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31441 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31442 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_19
  simp only [← c31440, ← c31441, ← c31442] at e_501_19
  have hr := e_501_19
  linear_combination hr

theorem publicBatchWrapper86_f9683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 3) = a (.wire 55 59) * a (.virt 10926) := by
  have c31443 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31444 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31445 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_0
  simp only [← c31443, ← c31444, ← c31445] at e_502_0
  have hr := e_502_0
  linear_combination hr

theorem publicBatchWrapper86_f9684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 7) = a (.wire 55 59) * a (.virt 10927) := by
  have c31446 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31447 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31448 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_1
  simp only [← c31446, ← c31447, ← c31448] at e_502_1
  have hr := e_502_1
  linear_combination hr

theorem publicBatchWrapper86_f9685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 11) = a (.wire 55 59) * a (.virt 10928) := by
  have c31449 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31450 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31451 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_2
  simp only [← c31449, ← c31450, ← c31451] at e_502_2
  have hr := e_502_2
  linear_combination hr

theorem publicBatchWrapper86_f9686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 15) = a (.wire 55 59) * a (.virt 10929) := by
  have c31452 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31453 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31454 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_3
  simp only [← c31452, ← c31453, ← c31454] at e_502_3
  have hr := e_502_3
  linear_combination hr

theorem publicBatchWrapper86_f9687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 19) = a (.wire 55 59) * a (.virt 10931) := by
  have c31455 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31456 := (publicBatchWrapper86_copies983 a h).1
  have c31457 := (publicBatchWrapper86_copies983 a h).2.1
  have e_502_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_4
  simp only [← c31455, ← c31456, ← c31457] at e_502_4
  have hr := e_502_4
  linear_combination hr

theorem publicBatchWrapper86_f9688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 23) = a (.wire 55 59) * a (.virt 10932) := by
  have c31458 := (publicBatchWrapper86_copies983 a h).2.2.1
  have c31459 := (publicBatchWrapper86_copies983 a h).2.2.2.1
  have c31460 := (publicBatchWrapper86_copies983 a h).2.2.2.2.1
  have e_502_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_5
  simp only [← c31458, ← c31459, ← c31460] at e_502_5
  have hr := e_502_5
  linear_combination hr

theorem publicBatchWrapper86_f9689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 27) = a (.wire 55 59) * a (.virt 10933) := by
  have c31461 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.1
  have c31462 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.1
  have c31463 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.1
  have e_502_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_6
  simp only [← c31461, ← c31462, ← c31463] at e_502_6
  have hr := e_502_6
  linear_combination hr

theorem publicBatchWrapper86_f9690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 31) = a (.wire 55 59) * a (.virt 10934) := by
  have c31464 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.1
  have c31465 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.1
  have c31466 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_502_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_7
  simp only [← c31464, ← c31465, ← c31466] at e_502_7
  have hr := e_502_7
  linear_combination hr

theorem publicBatchWrapper86_f9691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 35) = a (.wire 55 59) * a (.virt 10936) := by
  have c31467 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31468 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31469 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_8
  simp only [← c31467, ← c31468, ← c31469] at e_502_8
  have hr := e_502_8
  linear_combination hr

theorem publicBatchWrapper86_f9692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 39) = a (.wire 55 59) * a (.virt 10937) := by
  have c31470 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31471 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31472 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_9
  simp only [← c31470, ← c31471, ← c31472] at e_502_9
  have hr := e_502_9
  linear_combination hr

theorem publicBatchWrapper86_f9693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 43) = a (.wire 55 59) * a (.virt 10938) := by
  have c31473 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31474 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31475 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_10
  simp only [← c31473, ← c31474, ← c31475] at e_502_10
  have hr := e_502_10
  linear_combination hr

theorem publicBatchWrapper86_f9694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 47) = a (.wire 55 59) * a (.virt 10939) := by
  have c31476 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31477 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31478 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_11
  simp only [← c31476, ← c31477, ← c31478] at e_502_11
  have hr := e_502_11
  linear_combination hr

theorem publicBatchWrapper86_f9695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 51) = a (.wire 55 59) * a (.virt 10941) := by
  have c31479 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31480 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31481 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_12
  simp only [← c31479, ← c31480, ← c31481] at e_502_12
  have hr := e_502_12
  linear_combination hr

theorem publicBatchWrapper86_f9696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 55) = a (.wire 55 59) * a (.virt 10942) := by
  have c31482 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31483 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31484 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_13
  simp only [← c31482, ← c31483, ← c31484] at e_502_13
  have hr := e_502_13
  linear_combination hr

theorem publicBatchWrapper86_f9697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 59) = a (.wire 55 59) * a (.virt 10943) := by
  have c31485 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31486 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31487 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_502_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_14
  simp only [← c31485, ← c31486, ← c31487] at e_502_14
  have hr := e_502_14
  linear_combination hr

theorem publicBatchWrapper86_f9698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 63) = a (.wire 55 59) * a (.virt 10944) := by
  have c31488 := (publicBatchWrapper86_copies984 a h).1
  have c31489 := (publicBatchWrapper86_copies984 a h).2.1
  have c31490 := (publicBatchWrapper86_copies984 a h).2.2.1
  have e_502_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_15
  simp only [← c31488, ← c31489, ← c31490] at e_502_15
  have hr := e_502_15
  linear_combination hr

theorem publicBatchWrapper86_f9699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 67) = a (.wire 55 59) * a (.virt 10946) := by
  have c31491 := (publicBatchWrapper86_copies984 a h).2.2.2.1
  have c31492 := (publicBatchWrapper86_copies984 a h).2.2.2.2.1
  have c31493 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.1
  have e_502_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_16
  simp only [← c31491, ← c31492, ← c31493] at e_502_16
  have hr := e_502_16
  linear_combination hr

theorem publicBatchWrapper86_f9700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 71) = a (.wire 55 59) * a (.virt 10947) := by
  have c31494 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.1
  have c31495 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.1
  have c31496 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.1
  have e_502_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_17
  simp only [← c31494, ← c31495, ← c31496] at e_502_17
  have hr := e_502_17
  linear_combination hr

theorem publicBatchWrapper86_f9701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 75) = a (.wire 55 59) * a (.virt 10948) := by
  have c31497 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.1
  have c31498 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31499 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_18
  simp only [← c31497, ← c31498, ← c31499] at e_502_18
  have hr := e_502_18
  linear_combination hr

theorem publicBatchWrapper86_f9702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 79) = a (.wire 55 59) * a (.virt 10949) := by
  have c31500 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31501 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31502 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_19
  simp only [← c31500, ← c31501, ← c31502] at e_502_19
  have hr := e_502_19
  linear_combination hr

theorem publicBatchWrapper86_f9703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 3) = a (.wire 55 59) * a (.virt 10951) := by
  have c31503 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31504 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31505 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_0
  simp only [← c31503, ← c31504, ← c31505] at e_503_0
  have hr := e_503_0
  linear_combination hr

theorem publicBatchWrapper86_f9704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 7) = a (.wire 55 59) * a (.virt 10952) := by
  have c31506 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31507 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31508 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_1
  simp only [← c31506, ← c31507, ← c31508] at e_503_1
  have hr := e_503_1
  linear_combination hr

theorem publicBatchWrapper86_f9705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 11) = a (.wire 55 59) * a (.virt 10953) := by
  have c31509 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31510 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31511 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_2
  simp only [← c31509, ← c31510, ← c31511] at e_503_2
  have hr := e_503_2
  linear_combination hr

theorem publicBatchWrapper86_f9706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 15) = a (.wire 55 59) * a (.virt 10954) := by
  have c31512 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31513 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31514 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_3
  simp only [← c31512, ← c31513, ← c31514] at e_503_3
  have hr := e_503_3
  linear_combination hr

theorem publicBatchWrapper86_f9707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 19) = a (.wire 55 59) * a (.virt 10956) := by
  have c31515 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31516 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31517 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_4
  simp only [← c31515, ← c31516, ← c31517] at e_503_4
  have hr := e_503_4
  linear_combination hr

theorem publicBatchWrapper86_f9708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 23) = a (.wire 55 59) * a (.virt 10957) := by
  have c31518 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31519 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31520 := (publicBatchWrapper86_copies985 a h).1
  have e_503_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_5
  simp only [← c31518, ← c31519, ← c31520] at e_503_5
  have hr := e_503_5
  linear_combination hr

theorem publicBatchWrapper86_f9709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 27) = a (.wire 55 59) * a (.virt 10958) := by
  have c31521 := (publicBatchWrapper86_copies985 a h).2.1
  have c31522 := (publicBatchWrapper86_copies985 a h).2.2.1
  have c31523 := (publicBatchWrapper86_copies985 a h).2.2.2.1
  have e_503_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_6
  simp only [← c31521, ← c31522, ← c31523] at e_503_6
  have hr := e_503_6
  linear_combination hr

theorem publicBatchWrapper86_f9710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 31) = a (.wire 55 59) * a (.virt 10959) := by
  have c31524 := (publicBatchWrapper86_copies985 a h).2.2.2.2.1
  have c31525 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.1
  have c31526 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.1
  have e_503_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_7
  simp only [← c31524, ← c31525, ← c31526] at e_503_7
  have hr := e_503_7
  linear_combination hr

end Plonky2Spec.Generated
