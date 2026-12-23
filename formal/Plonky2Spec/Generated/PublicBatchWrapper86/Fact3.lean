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

theorem publicBatchWrapper86_f2711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 35) = a (.wire 1 35) * a (.virt 49) := by
  have c10527 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10528 := (publicBatchWrapper86_copies329 a h).1
  have c10529 := (publicBatchWrapper86_copies329 a h).2.1
  have e_153_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_8
  simp only [← c10527, ← c10528, ← c10529] at e_153_8
  have hr := e_153_8
  linear_combination hr

theorem publicBatchWrapper86_f2712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 39) = a (.wire 1 35) * a (.virt 50) := by
  have c10530 := (publicBatchWrapper86_copies329 a h).2.2.1
  have c10531 := (publicBatchWrapper86_copies329 a h).2.2.2.1
  have c10532 := (publicBatchWrapper86_copies329 a h).2.2.2.2.1
  have e_153_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_9
  simp only [← c10530, ← c10531, ← c10532] at e_153_9
  have hr := e_153_9
  linear_combination hr

theorem publicBatchWrapper86_f2713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 43) = a (.wire 1 35) * a (.virt 51) := by
  have c10533 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.1
  have c10534 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.1
  have c10535 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.1
  have e_153_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_10
  simp only [← c10533, ← c10534, ← c10535] at e_153_10
  have hr := e_153_10
  linear_combination hr

theorem publicBatchWrapper86_f2714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 47) = a (.wire 1 35) * a (.virt 52) := by
  have c10536 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.1
  have c10537 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.1
  have c10538 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_153_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_11
  simp only [← c10536, ← c10537, ← c10538] at e_153_11
  have hr := e_153_11
  linear_combination hr

theorem publicBatchWrapper86_f2715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 51) = a (.wire 1 35) * a (.virt 54) := by
  have c10539 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10540 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10541 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_153_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_12
  simp only [← c10539, ← c10540, ← c10541] at e_153_12
  have hr := e_153_12
  linear_combination hr

theorem publicBatchWrapper86_f2716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 55) = a (.wire 1 35) * a (.virt 55) := by
  have c10542 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10543 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10544 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_153_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_13
  simp only [← c10542, ← c10543, ← c10544] at e_153_13
  have hr := e_153_13
  linear_combination hr

theorem publicBatchWrapper86_f2717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 59) = a (.wire 1 35) * a (.virt 56) := by
  have c10545 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10546 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10547 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_153_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_14
  simp only [← c10545, ← c10546, ← c10547] at e_153_14
  have hr := e_153_14
  linear_combination hr

theorem publicBatchWrapper86_f2718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 63) = a (.wire 1 35) * a (.virt 57) := by
  have c10548 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10549 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10550 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_153_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_15
  simp only [← c10548, ← c10549, ← c10550] at e_153_15
  have hr := e_153_15
  linear_combination hr

theorem publicBatchWrapper86_f2719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 67) = a (.wire 1 35) * a (.virt 59) := by
  have c10551 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10552 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10553 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_153_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_16
  simp only [← c10551, ← c10552, ← c10553] at e_153_16
  have hr := e_153_16
  linear_combination hr

theorem publicBatchWrapper86_f2720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 71) = a (.wire 1 35) * a (.virt 60) := by
  have c10554 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10555 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10556 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_153_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_17
  simp only [← c10554, ← c10555, ← c10556] at e_153_17
  have hr := e_153_17
  linear_combination hr

theorem publicBatchWrapper86_f2721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 75) = a (.wire 1 35) * a (.virt 61) := by
  have c10557 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10558 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10559 := (publicBatchWrapper86_copies329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_153_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_18
  simp only [← c10557, ← c10558, ← c10559] at e_153_18
  have hr := e_153_18
  linear_combination hr

theorem publicBatchWrapper86_f2722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 79) = a (.wire 1 35) * a (.virt 62) := by
  have c10560 := (publicBatchWrapper86_copies330 a h).1
  have c10561 := (publicBatchWrapper86_copies330 a h).2.1
  have c10562 := (publicBatchWrapper86_copies330 a h).2.2.1
  have e_153_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_19
  simp only [← c10560, ← c10561, ← c10562] at e_153_19
  have hr := e_153_19
  linear_combination hr

theorem publicBatchWrapper86_f2723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 3) = a (.wire 1 35) * a (.virt 64) := by
  have c10563 := (publicBatchWrapper86_copies330 a h).2.2.2.1
  have c10564 := (publicBatchWrapper86_copies330 a h).2.2.2.2.1
  have c10565 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.1
  have e_154_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_0
  simp only [← c10563, ← c10564, ← c10565] at e_154_0
  have hr := e_154_0
  linear_combination hr

theorem publicBatchWrapper86_f2724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 7) = a (.wire 1 35) * a (.virt 65) := by
  have c10566 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.1
  have c10567 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.1
  have c10568 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.1
  have e_154_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_1
  simp only [← c10566, ← c10567, ← c10568] at e_154_1
  have hr := e_154_1
  linear_combination hr

theorem publicBatchWrapper86_f2725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 11) = a (.wire 1 35) * a (.virt 66) := by
  have c10569 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.1
  have c10570 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10571 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_154_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_2
  simp only [← c10569, ← c10570, ← c10571] at e_154_2
  have hr := e_154_2
  linear_combination hr

theorem publicBatchWrapper86_f2726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 15) = a (.wire 1 35) * a (.virt 67) := by
  have c10572 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10573 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10574 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_154_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_3
  simp only [← c10572, ← c10573, ← c10574] at e_154_3
  have hr := e_154_3
  linear_combination hr

theorem publicBatchWrapper86_f2727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 19) = a (.wire 1 35) * a (.virt 69) := by
  have c10575 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10576 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10577 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_154_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_4
  simp only [← c10575, ← c10576, ← c10577] at e_154_4
  have hr := e_154_4
  linear_combination hr

theorem publicBatchWrapper86_f2728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 23) = a (.wire 1 35) * a (.virt 70) := by
  have c10578 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10579 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10580 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_154_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_5
  simp only [← c10578, ← c10579, ← c10580] at e_154_5
  have hr := e_154_5
  linear_combination hr

theorem publicBatchWrapper86_f2729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 27) = a (.wire 1 35) * a (.virt 71) := by
  have c10581 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10582 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10583 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_154_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_6
  simp only [← c10581, ← c10582, ← c10583] at e_154_6
  have hr := e_154_6
  linear_combination hr

theorem publicBatchWrapper86_f2730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 31) = a (.wire 1 35) * a (.virt 72) := by
  have c10584 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10585 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10586 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_154_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_7
  simp only [← c10584, ← c10585, ← c10586] at e_154_7
  have hr := e_154_7
  linear_combination hr

theorem publicBatchWrapper86_f2731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 35) = a (.wire 1 35) * a (.virt 74) := by
  have c10587 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10588 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10589 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_154_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_8
  simp only [← c10587, ← c10588, ← c10589] at e_154_8
  have hr := e_154_8
  linear_combination hr

theorem publicBatchWrapper86_f2732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 39) = a (.wire 1 35) * a (.virt 75) := by
  have c10590 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10591 := (publicBatchWrapper86_copies330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10592 := (publicBatchWrapper86_copies331 a h).1
  have e_154_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_9
  simp only [← c10590, ← c10591, ← c10592] at e_154_9
  have hr := e_154_9
  linear_combination hr

theorem publicBatchWrapper86_f2733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 43) = a (.wire 1 35) * a (.virt 76) := by
  have c10593 := (publicBatchWrapper86_copies331 a h).2.1
  have c10594 := (publicBatchWrapper86_copies331 a h).2.2.1
  have c10595 := (publicBatchWrapper86_copies331 a h).2.2.2.1
  have e_154_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_10
  simp only [← c10593, ← c10594, ← c10595] at e_154_10
  have hr := e_154_10
  linear_combination hr

theorem publicBatchWrapper86_f2734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 47) = a (.wire 1 35) * a (.virt 77) := by
  have c10596 := (publicBatchWrapper86_copies331 a h).2.2.2.2.1
  have c10597 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.1
  have c10598 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.1
  have e_154_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_11
  simp only [← c10596, ← c10597, ← c10598] at e_154_11
  have hr := e_154_11
  linear_combination hr

theorem publicBatchWrapper86_f2735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 51) = a (.wire 1 35) * a (.virt 79) := by
  have c10599 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.1
  have c10600 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.1
  have c10601 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.1
  have e_154_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_12
  simp only [← c10599, ← c10600, ← c10601] at e_154_12
  have hr := e_154_12
  linear_combination hr

theorem publicBatchWrapper86_f2736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 55) = a (.wire 1 35) * a (.virt 80) := by
  have c10602 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10603 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10604 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_154_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_13
  simp only [← c10602, ← c10603, ← c10604] at e_154_13
  have hr := e_154_13
  linear_combination hr

theorem publicBatchWrapper86_f2737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 59) = a (.wire 1 35) * a (.virt 81) := by
  have c10605 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10606 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10607 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_154_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_14
  simp only [← c10605, ← c10606, ← c10607] at e_154_14
  have hr := e_154_14
  linear_combination hr

theorem publicBatchWrapper86_f2738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 63) = a (.wire 1 35) * a (.virt 82) := by
  have c10608 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10609 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10610 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_154_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_15
  simp only [← c10608, ← c10609, ← c10610] at e_154_15
  have hr := e_154_15
  linear_combination hr

theorem publicBatchWrapper86_f2739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 67) = a (.wire 1 35) * a (.virt 84) := by
  have c10611 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10612 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10613 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_154_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_16
  simp only [← c10611, ← c10612, ← c10613] at e_154_16
  have hr := e_154_16
  linear_combination hr

theorem publicBatchWrapper86_f2740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 71) = a (.wire 1 35) * a (.virt 85) := by
  have c10614 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10615 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10616 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_154_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_17
  simp only [← c10614, ← c10615, ← c10616] at e_154_17
  have hr := e_154_17
  linear_combination hr

theorem publicBatchWrapper86_f2741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 75) = a (.wire 1 35) * a (.virt 86) := by
  have c10617 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10618 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10619 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_154_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_18
  simp only [← c10617, ← c10618, ← c10619] at e_154_18
  have hr := e_154_18
  linear_combination hr

theorem publicBatchWrapper86_f2742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 154 79) = a (.wire 1 35) * a (.virt 87) := by
  have c10620 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10621 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10622 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_154_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_154_19
  simp only [← c10620, ← c10621, ← c10622] at e_154_19
  have hr := e_154_19
  linear_combination hr

theorem publicBatchWrapper86_f2743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 3) = a (.wire 1 35) * a (.virt 89) := by
  have c10623 := (publicBatchWrapper86_copies331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10624 := (publicBatchWrapper86_copies332 a h).1
  have c10625 := (publicBatchWrapper86_copies332 a h).2.1
  have e_155_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_0
  simp only [← c10623, ← c10624, ← c10625] at e_155_0
  have hr := e_155_0
  linear_combination hr

theorem publicBatchWrapper86_f2744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 7) = a (.wire 1 35) * a (.virt 90) := by
  have c10626 := (publicBatchWrapper86_copies332 a h).2.2.1
  have c10627 := (publicBatchWrapper86_copies332 a h).2.2.2.1
  have c10628 := (publicBatchWrapper86_copies332 a h).2.2.2.2.1
  have e_155_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_1
  simp only [← c10626, ← c10627, ← c10628] at e_155_1
  have hr := e_155_1
  linear_combination hr

theorem publicBatchWrapper86_f2745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 11) = a (.wire 1 35) * a (.virt 91) := by
  have c10629 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.1
  have c10630 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.1
  have c10631 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.1
  have e_155_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_2
  simp only [← c10629, ← c10630, ← c10631] at e_155_2
  have hr := e_155_2
  linear_combination hr

theorem publicBatchWrapper86_f2746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 15) = a (.wire 1 35) * a (.virt 92) := by
  have c10632 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.1
  have c10633 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.1
  have c10634 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_155_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_3
  simp only [← c10632, ← c10633, ← c10634] at e_155_3
  have hr := e_155_3
  linear_combination hr

theorem publicBatchWrapper86_f2747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 19) = a (.wire 1 35) * a (.virt 94) := by
  have c10635 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10636 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10637 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_155_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_4
  simp only [← c10635, ← c10636, ← c10637] at e_155_4
  have hr := e_155_4
  linear_combination hr

theorem publicBatchWrapper86_f2748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 23) = a (.wire 1 35) * a (.virt 95) := by
  have c10638 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10639 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10640 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_155_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_5
  simp only [← c10638, ← c10639, ← c10640] at e_155_5
  have hr := e_155_5
  linear_combination hr

theorem publicBatchWrapper86_f2749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 27) = a (.wire 1 35) * a (.virt 96) := by
  have c10641 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10642 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10643 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_155_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_6
  simp only [← c10641, ← c10642, ← c10643] at e_155_6
  have hr := e_155_6
  linear_combination hr

theorem publicBatchWrapper86_f2750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 31) = a (.wire 1 35) * a (.virt 97) := by
  have c10644 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10645 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10646 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_155_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_7
  simp only [← c10644, ← c10645, ← c10646] at e_155_7
  have hr := e_155_7
  linear_combination hr

theorem publicBatchWrapper86_f2751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 35) = a (.wire 1 35) * a (.virt 99) := by
  have c10647 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10648 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10649 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_155_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_8
  simp only [← c10647, ← c10648, ← c10649] at e_155_8
  have hr := e_155_8
  linear_combination hr

theorem publicBatchWrapper86_f2752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 39) = a (.wire 1 35) * a (.virt 100) := by
  have c10650 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10651 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10652 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_155_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_9
  simp only [← c10650, ← c10651, ← c10652] at e_155_9
  have hr := e_155_9
  linear_combination hr

theorem publicBatchWrapper86_f2753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 43) = a (.wire 1 35) * a (.virt 101) := by
  have c10653 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10654 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10655 := (publicBatchWrapper86_copies332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_155_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_10
  simp only [← c10653, ← c10654, ← c10655] at e_155_10
  have hr := e_155_10
  linear_combination hr

theorem publicBatchWrapper86_f2754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 47) = a (.wire 1 35) * a (.virt 102) := by
  have c10656 := (publicBatchWrapper86_copies333 a h).1
  have c10657 := (publicBatchWrapper86_copies333 a h).2.1
  have c10658 := (publicBatchWrapper86_copies333 a h).2.2.1
  have e_155_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_11
  simp only [← c10656, ← c10657, ← c10658] at e_155_11
  have hr := e_155_11
  linear_combination hr

theorem publicBatchWrapper86_f2755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 51) = a (.wire 1 35) * a (.virt 104) := by
  have c10659 := (publicBatchWrapper86_copies333 a h).2.2.2.1
  have c10660 := (publicBatchWrapper86_copies333 a h).2.2.2.2.1
  have c10661 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.1
  have e_155_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_12
  simp only [← c10659, ← c10660, ← c10661] at e_155_12
  have hr := e_155_12
  linear_combination hr

theorem publicBatchWrapper86_f2756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 55) = a (.wire 1 35) * a (.virt 105) := by
  have c10662 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.1
  have c10663 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.1
  have c10664 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.1
  have e_155_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_13
  simp only [← c10662, ← c10663, ← c10664] at e_155_13
  have hr := e_155_13
  linear_combination hr

theorem publicBatchWrapper86_f2757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 59) = a (.wire 1 35) * a (.virt 106) := by
  have c10665 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.1
  have c10666 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10667 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_155_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_14
  simp only [← c10665, ← c10666, ← c10667] at e_155_14
  have hr := e_155_14
  linear_combination hr

theorem publicBatchWrapper86_f2758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 63) = a (.wire 1 35) * a (.virt 107) := by
  have c10668 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10669 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10670 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_155_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_15
  simp only [← c10668, ← c10669, ← c10670] at e_155_15
  have hr := e_155_15
  linear_combination hr

theorem publicBatchWrapper86_f2759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 67) = a (.wire 1 35) * a (.virt 109) := by
  have c10671 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10672 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10673 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_155_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_16
  simp only [← c10671, ← c10672, ← c10673] at e_155_16
  have hr := e_155_16
  linear_combination hr

theorem publicBatchWrapper86_f2760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 71) = a (.wire 1 35) * a (.virt 110) := by
  have c10674 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10675 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10676 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_155_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_17
  simp only [← c10674, ← c10675, ← c10676] at e_155_17
  have hr := e_155_17
  linear_combination hr

theorem publicBatchWrapper86_f2761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 75) = a (.wire 1 35) * a (.virt 111) := by
  have c10677 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10678 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10679 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_155_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_18
  simp only [← c10677, ← c10678, ← c10679] at e_155_18
  have hr := e_155_18
  linear_combination hr

theorem publicBatchWrapper86_f2762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 155 79) = a (.wire 1 35) * a (.virt 112) := by
  have c10680 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10681 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10682 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_155_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_155_19
  simp only [← c10680, ← c10681, ← c10682] at e_155_19
  have hr := e_155_19
  linear_combination hr

theorem publicBatchWrapper86_f2763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 3) = a (.wire 1 35) * a (.virt 114) := by
  have c10683 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10684 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10685 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_156_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_0
  simp only [← c10683, ← c10684, ← c10685] at e_156_0
  have hr := e_156_0
  linear_combination hr

theorem publicBatchWrapper86_f2764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 7) = a (.wire 1 35) * a (.virt 115) := by
  have c10686 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10687 := (publicBatchWrapper86_copies333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10688 := (publicBatchWrapper86_copies334 a h).1
  have e_156_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_1
  simp only [← c10686, ← c10687, ← c10688] at e_156_1
  have hr := e_156_1
  linear_combination hr

theorem publicBatchWrapper86_f2765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 11) = a (.wire 1 35) * a (.virt 116) := by
  have c10689 := (publicBatchWrapper86_copies334 a h).2.1
  have c10690 := (publicBatchWrapper86_copies334 a h).2.2.1
  have c10691 := (publicBatchWrapper86_copies334 a h).2.2.2.1
  have e_156_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_2
  simp only [← c10689, ← c10690, ← c10691] at e_156_2
  have hr := e_156_2
  linear_combination hr

theorem publicBatchWrapper86_f2766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 15) = a (.wire 1 35) * a (.virt 117) := by
  have c10692 := (publicBatchWrapper86_copies334 a h).2.2.2.2.1
  have c10693 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.1
  have c10694 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.1
  have e_156_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_3
  simp only [← c10692, ← c10693, ← c10694] at e_156_3
  have hr := e_156_3
  linear_combination hr

theorem publicBatchWrapper86_f2767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 19) = a (.wire 1 35) * a (.virt 119) := by
  have c10695 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.1
  have c10696 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.1
  have c10697 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.1
  have e_156_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_4
  simp only [← c10695, ← c10696, ← c10697] at e_156_4
  have hr := e_156_4
  linear_combination hr

theorem publicBatchWrapper86_f2768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 23) = a (.wire 1 35) * a (.virt 120) := by
  have c10698 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10699 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10700 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_156_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_5
  simp only [← c10698, ← c10699, ← c10700] at e_156_5
  have hr := e_156_5
  linear_combination hr

theorem publicBatchWrapper86_f2769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 27) = a (.wire 1 35) * a (.virt 121) := by
  have c10701 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10702 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10703 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_156_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_6
  simp only [← c10701, ← c10702, ← c10703] at e_156_6
  have hr := e_156_6
  linear_combination hr

theorem publicBatchWrapper86_f2770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 31) = a (.wire 1 35) * a (.virt 122) := by
  have c10704 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10705 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10706 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_156_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_7
  simp only [← c10704, ← c10705, ← c10706] at e_156_7
  have hr := e_156_7
  linear_combination hr

theorem publicBatchWrapper86_f2771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 35) = a (.wire 1 35) * a (.virt 124) := by
  have c10707 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10708 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10709 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_156_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_8
  simp only [← c10707, ← c10708, ← c10709] at e_156_8
  have hr := e_156_8
  linear_combination hr

theorem publicBatchWrapper86_f2772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 39) = a (.wire 1 35) * a (.virt 125) := by
  have c10710 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10711 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10712 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_156_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_9
  simp only [← c10710, ← c10711, ← c10712] at e_156_9
  have hr := e_156_9
  linear_combination hr

theorem publicBatchWrapper86_f2773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 43) = a (.wire 1 35) * a (.virt 126) := by
  have c10713 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10714 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10715 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_156_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_10
  simp only [← c10713, ← c10714, ← c10715] at e_156_10
  have hr := e_156_10
  linear_combination hr

theorem publicBatchWrapper86_f2774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 47) = a (.wire 1 35) * a (.virt 127) := by
  have c10716 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10717 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10718 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_156_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_11
  simp only [← c10716, ← c10717, ← c10718] at e_156_11
  have hr := e_156_11
  linear_combination hr

theorem publicBatchWrapper86_f2775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 51) = a (.wire 1 35) * a (.virt 129) := by
  have c10719 := (publicBatchWrapper86_copies334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10720 := (publicBatchWrapper86_copies335 a h).1
  have c10721 := (publicBatchWrapper86_copies335 a h).2.1
  have e_156_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_12
  simp only [← c10719, ← c10720, ← c10721] at e_156_12
  have hr := e_156_12
  linear_combination hr

theorem publicBatchWrapper86_f2776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 55) = a (.wire 1 35) * a (.virt 130) := by
  have c10722 := (publicBatchWrapper86_copies335 a h).2.2.1
  have c10723 := (publicBatchWrapper86_copies335 a h).2.2.2.1
  have c10724 := (publicBatchWrapper86_copies335 a h).2.2.2.2.1
  have e_156_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_13
  simp only [← c10722, ← c10723, ← c10724] at e_156_13
  have hr := e_156_13
  linear_combination hr

theorem publicBatchWrapper86_f2777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 59) = a (.wire 1 35) * a (.virt 131) := by
  have c10725 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.1
  have c10726 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.1
  have c10727 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.1
  have e_156_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_14
  simp only [← c10725, ← c10726, ← c10727] at e_156_14
  have hr := e_156_14
  linear_combination hr

theorem publicBatchWrapper86_f2778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 63) = a (.wire 1 35) * a (.virt 132) := by
  have c10728 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.1
  have c10729 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.1
  have c10730 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_156_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_15
  simp only [← c10728, ← c10729, ← c10730] at e_156_15
  have hr := e_156_15
  linear_combination hr

theorem publicBatchWrapper86_f2779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 67) = a (.wire 1 35) * a (.virt 134) := by
  have c10731 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10732 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10733 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_156_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_16
  simp only [← c10731, ← c10732, ← c10733] at e_156_16
  have hr := e_156_16
  linear_combination hr

theorem publicBatchWrapper86_f2780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 71) = a (.wire 1 35) * a (.virt 135) := by
  have c10734 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10735 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10736 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_156_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_17
  simp only [← c10734, ← c10735, ← c10736] at e_156_17
  have hr := e_156_17
  linear_combination hr

theorem publicBatchWrapper86_f2781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 75) = a (.wire 1 35) * a (.virt 136) := by
  have c10737 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10738 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10739 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_156_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_18
  simp only [← c10737, ← c10738, ← c10739] at e_156_18
  have hr := e_156_18
  linear_combination hr

theorem publicBatchWrapper86_f2782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 156 79) = a (.wire 1 35) * a (.virt 137) := by
  have c10740 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10741 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10742 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_156_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_156_19
  simp only [← c10740, ← c10741, ← c10742] at e_156_19
  have hr := e_156_19
  linear_combination hr

theorem publicBatchWrapper86_f2783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 3) = a (.wire 1 35) * a (.virt 139) := by
  have c10743 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10744 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10745 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_157_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_0
  simp only [← c10743, ← c10744, ← c10745] at e_157_0
  have hr := e_157_0
  linear_combination hr

theorem publicBatchWrapper86_f2784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 7) = a (.wire 1 35) * a (.virt 140) := by
  have c10746 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10747 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10748 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_157_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_1
  simp only [← c10746, ← c10747, ← c10748] at e_157_1
  have hr := e_157_1
  linear_combination hr

theorem publicBatchWrapper86_f2785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 11) = a (.wire 1 35) * a (.virt 141) := by
  have c10749 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10750 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10751 := (publicBatchWrapper86_copies335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_157_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_2
  simp only [← c10749, ← c10750, ← c10751] at e_157_2
  have hr := e_157_2
  linear_combination hr

theorem publicBatchWrapper86_f2786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 15) = a (.wire 1 35) * a (.virt 142) := by
  have c10752 := (publicBatchWrapper86_copies336 a h).1
  have c10753 := (publicBatchWrapper86_copies336 a h).2.1
  have c10754 := (publicBatchWrapper86_copies336 a h).2.2.1
  have e_157_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_3
  simp only [← c10752, ← c10753, ← c10754] at e_157_3
  have hr := e_157_3
  linear_combination hr

theorem publicBatchWrapper86_f2787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 19) = a (.wire 1 35) * a (.virt 144) := by
  have c10755 := (publicBatchWrapper86_copies336 a h).2.2.2.1
  have c10756 := (publicBatchWrapper86_copies336 a h).2.2.2.2.1
  have c10757 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.1
  have e_157_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_4
  simp only [← c10755, ← c10756, ← c10757] at e_157_4
  have hr := e_157_4
  linear_combination hr

theorem publicBatchWrapper86_f2788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 23) = a (.wire 1 35) * a (.virt 145) := by
  have c10758 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.1
  have c10759 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.1
  have c10760 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.1
  have e_157_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_5
  simp only [← c10758, ← c10759, ← c10760] at e_157_5
  have hr := e_157_5
  linear_combination hr

theorem publicBatchWrapper86_f2789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 27) = a (.wire 1 35) * a (.virt 146) := by
  have c10761 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.1
  have c10762 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10763 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_157_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_6
  simp only [← c10761, ← c10762, ← c10763] at e_157_6
  have hr := e_157_6
  linear_combination hr

theorem publicBatchWrapper86_f2790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 31) = a (.wire 1 35) * a (.virt 147) := by
  have c10764 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10765 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10766 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_157_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_7
  simp only [← c10764, ← c10765, ← c10766] at e_157_7
  have hr := e_157_7
  linear_combination hr

theorem publicBatchWrapper86_f2791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 35) = a (.wire 1 35) * a (.virt 149) := by
  have c10767 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10768 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10769 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_157_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_8
  simp only [← c10767, ← c10768, ← c10769] at e_157_8
  have hr := e_157_8
  linear_combination hr

theorem publicBatchWrapper86_f2792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 39) = a (.wire 1 35) * a (.virt 150) := by
  have c10770 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10771 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10772 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_157_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_9
  simp only [← c10770, ← c10771, ← c10772] at e_157_9
  have hr := e_157_9
  linear_combination hr

theorem publicBatchWrapper86_f2793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 43) = a (.wire 1 35) * a (.virt 151) := by
  have c10773 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10774 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10775 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_157_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_10
  simp only [← c10773, ← c10774, ← c10775] at e_157_10
  have hr := e_157_10
  linear_combination hr

theorem publicBatchWrapper86_f2794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 47) = a (.wire 1 35) * a (.virt 152) := by
  have c10776 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10777 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10778 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_157_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_11
  simp only [← c10776, ← c10777, ← c10778] at e_157_11
  have hr := e_157_11
  linear_combination hr

theorem publicBatchWrapper86_f2795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 51) = a (.wire 1 35) * a (.virt 154) := by
  have c10779 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10780 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10781 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_157_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_12
  simp only [← c10779, ← c10780, ← c10781] at e_157_12
  have hr := e_157_12
  linear_combination hr

theorem publicBatchWrapper86_f2796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 55) = a (.wire 1 35) * a (.virt 155) := by
  have c10782 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10783 := (publicBatchWrapper86_copies336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10784 := (publicBatchWrapper86_copies337 a h).1
  have e_157_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_13
  simp only [← c10782, ← c10783, ← c10784] at e_157_13
  have hr := e_157_13
  linear_combination hr

theorem publicBatchWrapper86_f2797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 59) = a (.wire 1 35) * a (.virt 156) := by
  have c10785 := (publicBatchWrapper86_copies337 a h).2.1
  have c10786 := (publicBatchWrapper86_copies337 a h).2.2.1
  have c10787 := (publicBatchWrapper86_copies337 a h).2.2.2.1
  have e_157_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_14
  simp only [← c10785, ← c10786, ← c10787] at e_157_14
  have hr := e_157_14
  linear_combination hr

theorem publicBatchWrapper86_f2798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 63) = a (.wire 1 35) * a (.virt 157) := by
  have c10788 := (publicBatchWrapper86_copies337 a h).2.2.2.2.1
  have c10789 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.1
  have c10790 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.1
  have e_157_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_15
  simp only [← c10788, ← c10789, ← c10790] at e_157_15
  have hr := e_157_15
  linear_combination hr

theorem publicBatchWrapper86_f2799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 67) = a (.wire 1 35) * a (.virt 159) := by
  have c10791 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.1
  have c10792 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.1
  have c10793 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.1
  have e_157_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_16
  simp only [← c10791, ← c10792, ← c10793] at e_157_16
  have hr := e_157_16
  linear_combination hr

theorem publicBatchWrapper86_f2800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 71) = a (.wire 1 35) * a (.virt 160) := by
  have c10794 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10795 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10796 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_157_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_17
  simp only [← c10794, ← c10795, ← c10796] at e_157_17
  have hr := e_157_17
  linear_combination hr

theorem publicBatchWrapper86_f2801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 75) = a (.wire 1 35) * a (.virt 161) := by
  have c10797 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10798 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10799 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_157_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_18
  simp only [← c10797, ← c10798, ← c10799] at e_157_18
  have hr := e_157_18
  linear_combination hr

theorem publicBatchWrapper86_f2802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 157 79) = a (.wire 1 35) * a (.virt 162) := by
  have c10800 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10801 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10802 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_157_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_157_19
  simp only [← c10800, ← c10801, ← c10802] at e_157_19
  have hr := e_157_19
  linear_combination hr

theorem publicBatchWrapper86_f2803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 3) = a (.wire 1 35) * a (.virt 164) := by
  have c10803 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10804 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10805 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_158_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_0
  simp only [← c10803, ← c10804, ← c10805] at e_158_0
  have hr := e_158_0
  linear_combination hr

theorem publicBatchWrapper86_f2804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 7) = a (.wire 1 35) * a (.virt 165) := by
  have c10806 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10807 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10808 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_158_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_1
  simp only [← c10806, ← c10807, ← c10808] at e_158_1
  have hr := e_158_1
  linear_combination hr

theorem publicBatchWrapper86_f2805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 11) = a (.wire 1 35) * a (.virt 166) := by
  have c10809 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10810 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10811 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_158_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_2
  simp only [← c10809, ← c10810, ← c10811] at e_158_2
  have hr := e_158_2
  linear_combination hr

theorem publicBatchWrapper86_f2806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 15) = a (.wire 1 35) * a (.virt 167) := by
  have c10812 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10813 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10814 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_158_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_3
  simp only [← c10812, ← c10813, ← c10814] at e_158_3
  have hr := e_158_3
  linear_combination hr

theorem publicBatchWrapper86_f2807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 19) = a (.wire 1 71) * a (.virt 211) := by
  have c10815 := (publicBatchWrapper86_copies337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10816 := (publicBatchWrapper86_copies338 a h).1
  have c10817 := (publicBatchWrapper86_copies338 a h).2.1
  have e_158_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_4
  simp only [← c10815, ← c10816, ← c10817] at e_158_4
  have hr := e_158_4
  linear_combination hr

theorem publicBatchWrapper86_f2808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 23) = a (.wire 1 71) * a (.virt 212) := by
  have c10818 := (publicBatchWrapper86_copies338 a h).2.2.1
  have c10819 := (publicBatchWrapper86_copies338 a h).2.2.2.1
  have c10820 := (publicBatchWrapper86_copies338 a h).2.2.2.2.1
  have e_158_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_5
  simp only [← c10818, ← c10819, ← c10820] at e_158_5
  have hr := e_158_5
  linear_combination hr

theorem publicBatchWrapper86_f2809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 27) = a (.wire 1 71) * a (.virt 213) := by
  have c10821 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.1
  have c10822 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.1
  have c10823 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.1
  have e_158_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_6
  simp only [← c10821, ← c10822, ← c10823] at e_158_6
  have hr := e_158_6
  linear_combination hr

theorem publicBatchWrapper86_f2810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 31) = a (.wire 1 71) * a (.virt 214) := by
  have c10824 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.1
  have c10825 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.1
  have c10826 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_158_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_7
  simp only [← c10824, ← c10825, ← c10826] at e_158_7
  have hr := e_158_7
  linear_combination hr

theorem publicBatchWrapper86_f2811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 35) = a (.wire 1 71) * a (.virt 216) := by
  have c10827 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10828 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10829 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_158_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_8
  simp only [← c10827, ← c10828, ← c10829] at e_158_8
  have hr := e_158_8
  linear_combination hr

theorem publicBatchWrapper86_f2812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 39) = a (.wire 1 71) * a (.virt 217) := by
  have c10830 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10831 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10832 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_158_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_9
  simp only [← c10830, ← c10831, ← c10832] at e_158_9
  have hr := e_158_9
  linear_combination hr

theorem publicBatchWrapper86_f2813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 43) = a (.wire 1 71) * a (.virt 218) := by
  have c10833 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10834 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10835 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_158_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_10
  simp only [← c10833, ← c10834, ← c10835] at e_158_10
  have hr := e_158_10
  linear_combination hr

theorem publicBatchWrapper86_f2814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 47) = a (.wire 1 71) * a (.virt 219) := by
  have c10836 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10837 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10838 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_158_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_11
  simp only [← c10836, ← c10837, ← c10838] at e_158_11
  have hr := e_158_11
  linear_combination hr

theorem publicBatchWrapper86_f2815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 51) = a (.wire 1 71) * a (.virt 221) := by
  have c10839 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10840 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10841 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_158_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_12
  simp only [← c10839, ← c10840, ← c10841] at e_158_12
  have hr := e_158_12
  linear_combination hr

theorem publicBatchWrapper86_f2816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 55) = a (.wire 1 71) * a (.virt 222) := by
  have c10842 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10843 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10844 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_158_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_13
  simp only [← c10842, ← c10843, ← c10844] at e_158_13
  have hr := e_158_13
  linear_combination hr

theorem publicBatchWrapper86_f2817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 59) = a (.wire 1 71) * a (.virt 223) := by
  have c10845 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10846 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10847 := (publicBatchWrapper86_copies338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_158_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_14
  simp only [← c10845, ← c10846, ← c10847] at e_158_14
  have hr := e_158_14
  linear_combination hr

theorem publicBatchWrapper86_f2818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 63) = a (.wire 1 71) * a (.virt 224) := by
  have c10848 := (publicBatchWrapper86_copies339 a h).1
  have c10849 := (publicBatchWrapper86_copies339 a h).2.1
  have c10850 := (publicBatchWrapper86_copies339 a h).2.2.1
  have e_158_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_15
  simp only [← c10848, ← c10849, ← c10850] at e_158_15
  have hr := e_158_15
  linear_combination hr

theorem publicBatchWrapper86_f2819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 67) = a (.wire 1 71) * a (.virt 226) := by
  have c10851 := (publicBatchWrapper86_copies339 a h).2.2.2.1
  have c10852 := (publicBatchWrapper86_copies339 a h).2.2.2.2.1
  have c10853 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.1
  have e_158_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_16
  simp only [← c10851, ← c10852, ← c10853] at e_158_16
  have hr := e_158_16
  linear_combination hr

theorem publicBatchWrapper86_f2820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 71) = a (.wire 1 71) * a (.virt 227) := by
  have c10854 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.1
  have c10855 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.1
  have c10856 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.1
  have e_158_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_17
  simp only [← c10854, ← c10855, ← c10856] at e_158_17
  have hr := e_158_17
  linear_combination hr

theorem publicBatchWrapper86_f2821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 75) = a (.wire 1 71) * a (.virt 228) := by
  have c10857 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.1
  have c10858 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10859 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_158_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_18
  simp only [← c10857, ← c10858, ← c10859] at e_158_18
  have hr := e_158_18
  linear_combination hr

theorem publicBatchWrapper86_f2822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 158 79) = a (.wire 1 71) * a (.virt 229) := by
  have c10860 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10861 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10862 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_158_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_158_19
  simp only [← c10860, ← c10861, ← c10862] at e_158_19
  have hr := e_158_19
  linear_combination hr

theorem publicBatchWrapper86_f2823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 3) = a (.wire 1 71) * a (.virt 231) := by
  have c10863 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10864 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10865 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_159_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_0
  simp only [← c10863, ← c10864, ← c10865] at e_159_0
  have hr := e_159_0
  linear_combination hr

theorem publicBatchWrapper86_f2824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 7) = a (.wire 1 71) * a (.virt 232) := by
  have c10866 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10867 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10868 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_159_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_1
  simp only [← c10866, ← c10867, ← c10868] at e_159_1
  have hr := e_159_1
  linear_combination hr

theorem publicBatchWrapper86_f2825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 11) = a (.wire 1 71) * a (.virt 233) := by
  have c10869 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10870 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10871 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_159_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_2
  simp only [← c10869, ← c10870, ← c10871] at e_159_2
  have hr := e_159_2
  linear_combination hr

theorem publicBatchWrapper86_f2826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 15) = a (.wire 1 71) * a (.virt 234) := by
  have c10872 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10873 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10874 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_159_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_3
  simp only [← c10872, ← c10873, ← c10874] at e_159_3
  have hr := e_159_3
  linear_combination hr

theorem publicBatchWrapper86_f2827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 19) = a (.wire 1 71) * a (.virt 236) := by
  have c10875 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10876 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10877 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_159_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_4
  simp only [← c10875, ← c10876, ← c10877] at e_159_4
  have hr := e_159_4
  linear_combination hr

theorem publicBatchWrapper86_f2828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 23) = a (.wire 1 71) * a (.virt 237) := by
  have c10878 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10879 := (publicBatchWrapper86_copies339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10880 := (publicBatchWrapper86_copies340 a h).1
  have e_159_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_5
  simp only [← c10878, ← c10879, ← c10880] at e_159_5
  have hr := e_159_5
  linear_combination hr

theorem publicBatchWrapper86_f2829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 27) = a (.wire 1 71) * a (.virt 238) := by
  have c10881 := (publicBatchWrapper86_copies340 a h).2.1
  have c10882 := (publicBatchWrapper86_copies340 a h).2.2.1
  have c10883 := (publicBatchWrapper86_copies340 a h).2.2.2.1
  have e_159_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_6
  simp only [← c10881, ← c10882, ← c10883] at e_159_6
  have hr := e_159_6
  linear_combination hr

theorem publicBatchWrapper86_f2830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 31) = a (.wire 1 71) * a (.virt 239) := by
  have c10884 := (publicBatchWrapper86_copies340 a h).2.2.2.2.1
  have c10885 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.1
  have c10886 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.1
  have e_159_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_7
  simp only [← c10884, ← c10885, ← c10886] at e_159_7
  have hr := e_159_7
  linear_combination hr

theorem publicBatchWrapper86_f2831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 35) = a (.wire 1 71) * a (.virt 241) := by
  have c10887 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.1
  have c10888 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.1
  have c10889 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.1
  have e_159_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_8
  simp only [← c10887, ← c10888, ← c10889] at e_159_8
  have hr := e_159_8
  linear_combination hr

theorem publicBatchWrapper86_f2832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 39) = a (.wire 1 71) * a (.virt 242) := by
  have c10890 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10891 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10892 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_159_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_9
  simp only [← c10890, ← c10891, ← c10892] at e_159_9
  have hr := e_159_9
  linear_combination hr

theorem publicBatchWrapper86_f2833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 43) = a (.wire 1 71) * a (.virt 243) := by
  have c10893 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10894 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10895 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_159_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_10
  simp only [← c10893, ← c10894, ← c10895] at e_159_10
  have hr := e_159_10
  linear_combination hr

theorem publicBatchWrapper86_f2834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 47) = a (.wire 1 71) * a (.virt 244) := by
  have c10896 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10897 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10898 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_159_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_11
  simp only [← c10896, ← c10897, ← c10898] at e_159_11
  have hr := e_159_11
  linear_combination hr

theorem publicBatchWrapper86_f2835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 51) = a (.wire 1 71) * a (.virt 246) := by
  have c10899 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10900 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10901 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_159_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_12
  simp only [← c10899, ← c10900, ← c10901] at e_159_12
  have hr := e_159_12
  linear_combination hr

theorem publicBatchWrapper86_f2836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 55) = a (.wire 1 71) * a (.virt 247) := by
  have c10902 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10903 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10904 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_159_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_13
  simp only [← c10902, ← c10903, ← c10904] at e_159_13
  have hr := e_159_13
  linear_combination hr

theorem publicBatchWrapper86_f2837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 59) = a (.wire 1 71) * a (.virt 248) := by
  have c10905 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10906 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10907 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_159_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_14
  simp only [← c10905, ← c10906, ← c10907] at e_159_14
  have hr := e_159_14
  linear_combination hr

theorem publicBatchWrapper86_f2838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 63) = a (.wire 1 71) * a (.virt 249) := by
  have c10908 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10909 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10910 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_159_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_15
  simp only [← c10908, ← c10909, ← c10910] at e_159_15
  have hr := e_159_15
  linear_combination hr

theorem publicBatchWrapper86_f2839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 67) = a (.wire 1 71) * a (.virt 251) := by
  have c10911 := (publicBatchWrapper86_copies340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10912 := (publicBatchWrapper86_copies341 a h).1
  have c10913 := (publicBatchWrapper86_copies341 a h).2.1
  have e_159_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_16
  simp only [← c10911, ← c10912, ← c10913] at e_159_16
  have hr := e_159_16
  linear_combination hr

theorem publicBatchWrapper86_f2840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 71) = a (.wire 1 71) * a (.virt 252) := by
  have c10914 := (publicBatchWrapper86_copies341 a h).2.2.1
  have c10915 := (publicBatchWrapper86_copies341 a h).2.2.2.1
  have c10916 := (publicBatchWrapper86_copies341 a h).2.2.2.2.1
  have e_159_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_17
  simp only [← c10914, ← c10915, ← c10916] at e_159_17
  have hr := e_159_17
  linear_combination hr

theorem publicBatchWrapper86_f2841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 75) = a (.wire 1 71) * a (.virt 253) := by
  have c10917 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.1
  have c10918 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.1
  have c10919 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.1
  have e_159_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_18
  simp only [← c10917, ← c10918, ← c10919] at e_159_18
  have hr := e_159_18
  linear_combination hr

theorem publicBatchWrapper86_f2842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 159 79) = a (.wire 1 71) * a (.virt 254) := by
  have c10920 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.1
  have c10921 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.1
  have c10922 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_159_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_159_19
  simp only [← c10920, ← c10921, ← c10922] at e_159_19
  have hr := e_159_19
  linear_combination hr

theorem publicBatchWrapper86_f2843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 3) = a (.wire 1 71) * a (.virt 256) := by
  have c10923 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10924 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10925 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_160_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_0
  simp only [← c10923, ← c10924, ← c10925] at e_160_0
  have hr := e_160_0
  linear_combination hr

theorem publicBatchWrapper86_f2844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 7) = a (.wire 1 71) * a (.virt 257) := by
  have c10926 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10927 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10928 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_160_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_1
  simp only [← c10926, ← c10927, ← c10928] at e_160_1
  have hr := e_160_1
  linear_combination hr

theorem publicBatchWrapper86_f2845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 11) = a (.wire 1 71) * a (.virt 258) := by
  have c10929 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10930 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10931 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_160_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_2
  simp only [← c10929, ← c10930, ← c10931] at e_160_2
  have hr := e_160_2
  linear_combination hr

theorem publicBatchWrapper86_f2846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 15) = a (.wire 1 71) * a (.virt 259) := by
  have c10932 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10933 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10934 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_160_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_3
  simp only [← c10932, ← c10933, ← c10934] at e_160_3
  have hr := e_160_3
  linear_combination hr

theorem publicBatchWrapper86_f2847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 19) = a (.wire 1 71) * a (.virt 261) := by
  have c10935 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10936 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10937 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_160_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_4
  simp only [← c10935, ← c10936, ← c10937] at e_160_4
  have hr := e_160_4
  linear_combination hr

theorem publicBatchWrapper86_f2848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 23) = a (.wire 1 71) * a (.virt 262) := by
  have c10938 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10939 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10940 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_160_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_5
  simp only [← c10938, ← c10939, ← c10940] at e_160_5
  have hr := e_160_5
  linear_combination hr

theorem publicBatchWrapper86_f2849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 27) = a (.wire 1 71) * a (.virt 263) := by
  have c10941 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10942 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10943 := (publicBatchWrapper86_copies341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_160_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_6
  simp only [← c10941, ← c10942, ← c10943] at e_160_6
  have hr := e_160_6
  linear_combination hr

theorem publicBatchWrapper86_f2850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 31) = a (.wire 1 71) * a (.virt 264) := by
  have c10944 := (publicBatchWrapper86_copies342 a h).1
  have c10945 := (publicBatchWrapper86_copies342 a h).2.1
  have c10946 := (publicBatchWrapper86_copies342 a h).2.2.1
  have e_160_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_7
  simp only [← c10944, ← c10945, ← c10946] at e_160_7
  have hr := e_160_7
  linear_combination hr

theorem publicBatchWrapper86_f2851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 35) = a (.wire 1 71) * a (.virt 266) := by
  have c10947 := (publicBatchWrapper86_copies342 a h).2.2.2.1
  have c10948 := (publicBatchWrapper86_copies342 a h).2.2.2.2.1
  have c10949 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.1
  have e_160_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_8
  simp only [← c10947, ← c10948, ← c10949] at e_160_8
  have hr := e_160_8
  linear_combination hr

theorem publicBatchWrapper86_f2852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 39) = a (.wire 1 71) * a (.virt 267) := by
  have c10950 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.1
  have c10951 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.1
  have c10952 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.1
  have e_160_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_9
  simp only [← c10950, ← c10951, ← c10952] at e_160_9
  have hr := e_160_9
  linear_combination hr

theorem publicBatchWrapper86_f2853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 43) = a (.wire 1 71) * a (.virt 268) := by
  have c10953 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.1
  have c10954 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10955 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_160_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_10
  simp only [← c10953, ← c10954, ← c10955] at e_160_10
  have hr := e_160_10
  linear_combination hr

theorem publicBatchWrapper86_f2854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 47) = a (.wire 1 71) * a (.virt 269) := by
  have c10956 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10957 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10958 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_160_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_11
  simp only [← c10956, ← c10957, ← c10958] at e_160_11
  have hr := e_160_11
  linear_combination hr

theorem publicBatchWrapper86_f2855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 51) = a (.wire 1 71) * a (.virt 271) := by
  have c10959 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10960 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10961 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_160_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_12
  simp only [← c10959, ← c10960, ← c10961] at e_160_12
  have hr := e_160_12
  linear_combination hr

theorem publicBatchWrapper86_f2856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 55) = a (.wire 1 71) * a (.virt 272) := by
  have c10962 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10963 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10964 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_160_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_13
  simp only [← c10962, ← c10963, ← c10964] at e_160_13
  have hr := e_160_13
  linear_combination hr

theorem publicBatchWrapper86_f2857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 59) = a (.wire 1 71) * a (.virt 273) := by
  have c10965 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10966 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10967 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_160_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_14
  simp only [← c10965, ← c10966, ← c10967] at e_160_14
  have hr := e_160_14
  linear_combination hr

theorem publicBatchWrapper86_f2858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 63) = a (.wire 1 71) * a (.virt 274) := by
  have c10968 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10969 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10970 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_160_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_15
  simp only [← c10968, ← c10969, ← c10970] at e_160_15
  have hr := e_160_15
  linear_combination hr

theorem publicBatchWrapper86_f2859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 67) = a (.wire 1 71) * a (.virt 276) := by
  have c10971 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10972 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10973 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_160_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_16
  simp only [← c10971, ← c10972, ← c10973] at e_160_16
  have hr := e_160_16
  linear_combination hr

theorem publicBatchWrapper86_f2860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 71) = a (.wire 1 71) * a (.virt 277) := by
  have c10974 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10975 := (publicBatchWrapper86_copies342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10976 := (publicBatchWrapper86_copies343 a h).1
  have e_160_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_17
  simp only [← c10974, ← c10975, ← c10976] at e_160_17
  have hr := e_160_17
  linear_combination hr

theorem publicBatchWrapper86_f2861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 75) = a (.wire 1 71) * a (.virt 278) := by
  have c10977 := (publicBatchWrapper86_copies343 a h).2.1
  have c10978 := (publicBatchWrapper86_copies343 a h).2.2.1
  have c10979 := (publicBatchWrapper86_copies343 a h).2.2.2.1
  have e_160_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_18
  simp only [← c10977, ← c10978, ← c10979] at e_160_18
  have hr := e_160_18
  linear_combination hr

theorem publicBatchWrapper86_f2862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 160 79) = a (.wire 1 71) * a (.virt 279) := by
  have c10980 := (publicBatchWrapper86_copies343 a h).2.2.2.2.1
  have c10981 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.1
  have c10982 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.1
  have e_160_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row160 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_160_19
  simp only [← c10980, ← c10981, ← c10982] at e_160_19
  have hr := e_160_19
  linear_combination hr

theorem publicBatchWrapper86_f2863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 3) = a (.wire 1 71) * a (.virt 281) := by
  have c10983 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.1
  have c10984 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.1
  have c10985 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.1
  have e_161_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_0
  simp only [← c10983, ← c10984, ← c10985] at e_161_0
  have hr := e_161_0
  linear_combination hr

theorem publicBatchWrapper86_f2864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 7) = a (.wire 1 71) * a (.virt 282) := by
  have c10986 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10987 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10988 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_161_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_1
  simp only [← c10986, ← c10987, ← c10988] at e_161_1
  have hr := e_161_1
  linear_combination hr

theorem publicBatchWrapper86_f2865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 11) = a (.wire 1 71) * a (.virt 283) := by
  have c10989 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10990 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10991 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_161_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_2
  simp only [← c10989, ← c10990, ← c10991] at e_161_2
  have hr := e_161_2
  linear_combination hr

theorem publicBatchWrapper86_f2866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 15) = a (.wire 1 71) * a (.virt 284) := by
  have c10992 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10993 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10994 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_161_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_3
  simp only [← c10992, ← c10993, ← c10994] at e_161_3
  have hr := e_161_3
  linear_combination hr

theorem publicBatchWrapper86_f2867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 19) = a (.wire 1 71) * a (.virt 286) := by
  have c10995 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10996 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10997 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_161_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_4
  simp only [← c10995, ← c10996, ← c10997] at e_161_4
  have hr := e_161_4
  linear_combination hr

theorem publicBatchWrapper86_f2868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 23) = a (.wire 1 71) * a (.virt 287) := by
  have c10998 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10999 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11000 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_161_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_5
  simp only [← c10998, ← c10999, ← c11000] at e_161_5
  have hr := e_161_5
  linear_combination hr

theorem publicBatchWrapper86_f2869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 27) = a (.wire 1 71) * a (.virt 288) := by
  have c11001 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11002 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11003 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_161_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_6
  simp only [← c11001, ← c11002, ← c11003] at e_161_6
  have hr := e_161_6
  linear_combination hr

theorem publicBatchWrapper86_f2870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 31) = a (.wire 1 71) * a (.virt 289) := by
  have c11004 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11005 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11006 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_161_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_7
  simp only [← c11004, ← c11005, ← c11006] at e_161_7
  have hr := e_161_7
  linear_combination hr

theorem publicBatchWrapper86_f2871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 35) = a (.wire 1 71) * a (.virt 291) := by
  have c11007 := (publicBatchWrapper86_copies343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11008 := (publicBatchWrapper86_copies344 a h).1
  have c11009 := (publicBatchWrapper86_copies344 a h).2.1
  have e_161_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_8
  simp only [← c11007, ← c11008, ← c11009] at e_161_8
  have hr := e_161_8
  linear_combination hr

theorem publicBatchWrapper86_f2872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 39) = a (.wire 1 71) * a (.virt 292) := by
  have c11010 := (publicBatchWrapper86_copies344 a h).2.2.1
  have c11011 := (publicBatchWrapper86_copies344 a h).2.2.2.1
  have c11012 := (publicBatchWrapper86_copies344 a h).2.2.2.2.1
  have e_161_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_9
  simp only [← c11010, ← c11011, ← c11012] at e_161_9
  have hr := e_161_9
  linear_combination hr

theorem publicBatchWrapper86_f2873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 43) = a (.wire 1 71) * a (.virt 293) := by
  have c11013 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.1
  have c11014 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.1
  have c11015 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.1
  have e_161_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_10
  simp only [← c11013, ← c11014, ← c11015] at e_161_10
  have hr := e_161_10
  linear_combination hr

theorem publicBatchWrapper86_f2874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 47) = a (.wire 1 71) * a (.virt 294) := by
  have c11016 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.1
  have c11017 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.1
  have c11018 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_161_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_11
  simp only [← c11016, ← c11017, ← c11018] at e_161_11
  have hr := e_161_11
  linear_combination hr

theorem publicBatchWrapper86_f2875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 51) = a (.wire 1 71) * a (.virt 296) := by
  have c11019 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11020 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11021 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_161_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_12
  simp only [← c11019, ← c11020, ← c11021] at e_161_12
  have hr := e_161_12
  linear_combination hr

theorem publicBatchWrapper86_f2876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 55) = a (.wire 1 71) * a (.virt 297) := by
  have c11022 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11023 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11024 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_161_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_13
  simp only [← c11022, ← c11023, ← c11024] at e_161_13
  have hr := e_161_13
  linear_combination hr

theorem publicBatchWrapper86_f2877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 59) = a (.wire 1 71) * a (.virt 298) := by
  have c11025 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11026 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11027 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_161_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_14
  simp only [← c11025, ← c11026, ← c11027] at e_161_14
  have hr := e_161_14
  linear_combination hr

theorem publicBatchWrapper86_f2878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 63) = a (.wire 1 71) * a (.virt 299) := by
  have c11028 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11029 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11030 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_161_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_15
  simp only [← c11028, ← c11029, ← c11030] at e_161_15
  have hr := e_161_15
  linear_combination hr

theorem publicBatchWrapper86_f2879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 67) = a (.wire 1 71) * a (.virt 301) := by
  have c11031 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11032 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11033 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_161_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_16
  simp only [← c11031, ← c11032, ← c11033] at e_161_16
  have hr := e_161_16
  linear_combination hr

theorem publicBatchWrapper86_f2880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 71) = a (.wire 1 71) * a (.virt 302) := by
  have c11034 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11035 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11036 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_161_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_17
  simp only [← c11034, ← c11035, ← c11036] at e_161_17
  have hr := e_161_17
  linear_combination hr

theorem publicBatchWrapper86_f2881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 75) = a (.wire 1 71) * a (.virt 303) := by
  have c11037 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11038 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11039 := (publicBatchWrapper86_copies344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_161_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_18
  simp only [← c11037, ← c11038, ← c11039] at e_161_18
  have hr := e_161_18
  linear_combination hr

theorem publicBatchWrapper86_f2882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 161 79) = a (.wire 1 71) * a (.virt 304) := by
  have c11040 := (publicBatchWrapper86_copies345 a h).1
  have c11041 := (publicBatchWrapper86_copies345 a h).2.1
  have c11042 := (publicBatchWrapper86_copies345 a h).2.2.1
  have e_161_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row161 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_161_19
  simp only [← c11040, ← c11041, ← c11042] at e_161_19
  have hr := e_161_19
  linear_combination hr

theorem publicBatchWrapper86_f2883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 3) = a (.wire 1 71) * a (.virt 306) := by
  have c11043 := (publicBatchWrapper86_copies345 a h).2.2.2.1
  have c11044 := (publicBatchWrapper86_copies345 a h).2.2.2.2.1
  have c11045 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.1
  have e_162_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_0
  simp only [← c11043, ← c11044, ← c11045] at e_162_0
  have hr := e_162_0
  linear_combination hr

theorem publicBatchWrapper86_f2884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 7) = a (.wire 1 71) * a (.virt 307) := by
  have c11046 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.1
  have c11047 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.1
  have c11048 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.1
  have e_162_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_1
  simp only [← c11046, ← c11047, ← c11048] at e_162_1
  have hr := e_162_1
  linear_combination hr

theorem publicBatchWrapper86_f2885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 11) = a (.wire 1 71) * a (.virt 308) := by
  have c11049 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.1
  have c11050 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11051 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_162_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_2
  simp only [← c11049, ← c11050, ← c11051] at e_162_2
  have hr := e_162_2
  linear_combination hr

theorem publicBatchWrapper86_f2886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 15) = a (.wire 1 71) * a (.virt 309) := by
  have c11052 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11053 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11054 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_162_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_3
  simp only [← c11052, ← c11053, ← c11054] at e_162_3
  have hr := e_162_3
  linear_combination hr

theorem publicBatchWrapper86_f2887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 19) = a (.wire 1 71) * a (.virt 311) := by
  have c11055 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11056 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11057 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_162_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_4
  simp only [← c11055, ← c11056, ← c11057] at e_162_4
  have hr := e_162_4
  linear_combination hr

theorem publicBatchWrapper86_f2888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 23) = a (.wire 1 71) * a (.virt 312) := by
  have c11058 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11059 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11060 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_162_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_5
  simp only [← c11058, ← c11059, ← c11060] at e_162_5
  have hr := e_162_5
  linear_combination hr

theorem publicBatchWrapper86_f2889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 27) = a (.wire 1 71) * a (.virt 313) := by
  have c11061 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11062 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11063 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_162_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_6
  simp only [← c11061, ← c11062, ← c11063] at e_162_6
  have hr := e_162_6
  linear_combination hr

theorem publicBatchWrapper86_f2890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 31) = a (.wire 1 71) * a (.virt 314) := by
  have c11064 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11065 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11066 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_162_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_7
  simp only [← c11064, ← c11065, ← c11066] at e_162_7
  have hr := e_162_7
  linear_combination hr

theorem publicBatchWrapper86_f2891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 35) = a (.wire 1 71) * a (.virt 316) := by
  have c11067 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11068 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11069 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_162_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_8
  simp only [← c11067, ← c11068, ← c11069] at e_162_8
  have hr := e_162_8
  linear_combination hr

theorem publicBatchWrapper86_f2892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 39) = a (.wire 1 71) * a (.virt 317) := by
  have c11070 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11071 := (publicBatchWrapper86_copies345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11072 := (publicBatchWrapper86_copies346 a h).1
  have e_162_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_9
  simp only [← c11070, ← c11071, ← c11072] at e_162_9
  have hr := e_162_9
  linear_combination hr

theorem publicBatchWrapper86_f2893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 43) = a (.wire 1 71) * a (.virt 318) := by
  have c11073 := (publicBatchWrapper86_copies346 a h).2.1
  have c11074 := (publicBatchWrapper86_copies346 a h).2.2.1
  have c11075 := (publicBatchWrapper86_copies346 a h).2.2.2.1
  have e_162_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_10
  simp only [← c11073, ← c11074, ← c11075] at e_162_10
  have hr := e_162_10
  linear_combination hr

theorem publicBatchWrapper86_f2894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 47) = a (.wire 1 71) * a (.virt 319) := by
  have c11076 := (publicBatchWrapper86_copies346 a h).2.2.2.2.1
  have c11077 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.1
  have c11078 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.1
  have e_162_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_11
  simp only [← c11076, ← c11077, ← c11078] at e_162_11
  have hr := e_162_11
  linear_combination hr

theorem publicBatchWrapper86_f2895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 51) = a (.wire 1 71) * a (.virt 321) := by
  have c11079 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.1
  have c11080 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.1
  have c11081 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.1
  have e_162_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_12
  simp only [← c11079, ← c11080, ← c11081] at e_162_12
  have hr := e_162_12
  linear_combination hr

theorem publicBatchWrapper86_f2896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 55) = a (.wire 1 71) * a (.virt 322) := by
  have c11082 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11083 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11084 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_162_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_13
  simp only [← c11082, ← c11083, ← c11084] at e_162_13
  have hr := e_162_13
  linear_combination hr

theorem publicBatchWrapper86_f2897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 59) = a (.wire 1 71) * a (.virt 323) := by
  have c11085 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11086 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11087 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_162_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_14
  simp only [← c11085, ← c11086, ← c11087] at e_162_14
  have hr := e_162_14
  linear_combination hr

theorem publicBatchWrapper86_f2898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 63) = a (.wire 1 71) * a (.virt 324) := by
  have c11088 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11089 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11090 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_162_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_15
  simp only [← c11088, ← c11089, ← c11090] at e_162_15
  have hr := e_162_15
  linear_combination hr

theorem publicBatchWrapper86_f2899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 67) = a (.wire 1 71) * a (.virt 326) := by
  have c11091 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11092 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11093 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_162_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_16
  simp only [← c11091, ← c11092, ← c11093] at e_162_16
  have hr := e_162_16
  linear_combination hr

theorem publicBatchWrapper86_f2900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 71) = a (.wire 1 71) * a (.virt 327) := by
  have c11094 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11095 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11096 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_162_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_17
  simp only [← c11094, ← c11095, ← c11096] at e_162_17
  have hr := e_162_17
  linear_combination hr

theorem publicBatchWrapper86_f2901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 75) = a (.wire 1 71) * a (.virt 328) := by
  have c11097 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11098 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11099 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_162_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_18
  simp only [← c11097, ← c11098, ← c11099] at e_162_18
  have hr := e_162_18
  linear_combination hr

theorem publicBatchWrapper86_f2902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 162 79) = a (.wire 1 71) * a (.virt 329) := by
  have c11100 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11101 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11102 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_162_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row162 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_162_19
  simp only [← c11100, ← c11101, ← c11102] at e_162_19
  have hr := e_162_19
  linear_combination hr

theorem publicBatchWrapper86_f2903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 3) = a (.wire 1 71) * a (.virt 331) := by
  have c11103 := (publicBatchWrapper86_copies346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11104 := (publicBatchWrapper86_copies347 a h).1
  have c11105 := (publicBatchWrapper86_copies347 a h).2.1
  have e_163_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_0
  simp only [← c11103, ← c11104, ← c11105] at e_163_0
  have hr := e_163_0
  linear_combination hr

theorem publicBatchWrapper86_f2904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 7) = a (.wire 1 71) * a (.virt 332) := by
  have c11106 := (publicBatchWrapper86_copies347 a h).2.2.1
  have c11107 := (publicBatchWrapper86_copies347 a h).2.2.2.1
  have c11108 := (publicBatchWrapper86_copies347 a h).2.2.2.2.1
  have e_163_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_1
  simp only [← c11106, ← c11107, ← c11108] at e_163_1
  have hr := e_163_1
  linear_combination hr

theorem publicBatchWrapper86_f2905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 11) = a (.wire 1 71) * a (.virt 333) := by
  have c11109 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.1
  have c11110 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.1
  have c11111 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.1
  have e_163_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_2
  simp only [← c11109, ← c11110, ← c11111] at e_163_2
  have hr := e_163_2
  linear_combination hr

theorem publicBatchWrapper86_f2906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 15) = a (.wire 1 71) * a (.virt 334) := by
  have c11112 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.1
  have c11113 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.1
  have c11114 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_163_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_3
  simp only [← c11112, ← c11113, ← c11114] at e_163_3
  have hr := e_163_3
  linear_combination hr

theorem publicBatchWrapper86_f2907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 19) = a (.wire 1 71) * a (.virt 336) := by
  have c11115 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11116 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11117 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_163_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_4
  simp only [← c11115, ← c11116, ← c11117] at e_163_4
  have hr := e_163_4
  linear_combination hr

theorem publicBatchWrapper86_f2908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 23) = a (.wire 1 71) * a (.virt 337) := by
  have c11118 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11119 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11120 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_163_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_5
  simp only [← c11118, ← c11119, ← c11120] at e_163_5
  have hr := e_163_5
  linear_combination hr

theorem publicBatchWrapper86_f2909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 27) = a (.wire 1 71) * a (.virt 338) := by
  have c11121 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11122 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11123 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_163_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_6
  simp only [← c11121, ← c11122, ← c11123] at e_163_6
  have hr := e_163_6
  linear_combination hr

theorem publicBatchWrapper86_f2910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 31) = a (.wire 1 71) * a (.virt 339) := by
  have c11124 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11125 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11126 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_163_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_7
  simp only [← c11124, ← c11125, ← c11126] at e_163_7
  have hr := e_163_7
  linear_combination hr

theorem publicBatchWrapper86_f2911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 35) = a (.wire 1 71) * a (.virt 341) := by
  have c11127 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11128 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11129 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_163_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_8
  simp only [← c11127, ← c11128, ← c11129] at e_163_8
  have hr := e_163_8
  linear_combination hr

theorem publicBatchWrapper86_f2912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 39) = a (.wire 1 71) * a (.virt 342) := by
  have c11130 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11131 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11132 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_163_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_9
  simp only [← c11130, ← c11131, ← c11132] at e_163_9
  have hr := e_163_9
  linear_combination hr

theorem publicBatchWrapper86_f2913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 43) = a (.wire 1 71) * a (.virt 343) := by
  have c11133 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11134 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11135 := (publicBatchWrapper86_copies347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_163_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_10
  simp only [← c11133, ← c11134, ← c11135] at e_163_10
  have hr := e_163_10
  linear_combination hr

theorem publicBatchWrapper86_f2914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 47) = a (.wire 1 71) * a (.virt 344) := by
  have c11136 := (publicBatchWrapper86_copies348 a h).1
  have c11137 := (publicBatchWrapper86_copies348 a h).2.1
  have c11138 := (publicBatchWrapper86_copies348 a h).2.2.1
  have e_163_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_11
  simp only [← c11136, ← c11137, ← c11138] at e_163_11
  have hr := e_163_11
  linear_combination hr

theorem publicBatchWrapper86_f2915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 51) = a (.wire 1 71) * a (.virt 346) := by
  have c11139 := (publicBatchWrapper86_copies348 a h).2.2.2.1
  have c11140 := (publicBatchWrapper86_copies348 a h).2.2.2.2.1
  have c11141 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.1
  have e_163_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_12
  simp only [← c11139, ← c11140, ← c11141] at e_163_12
  have hr := e_163_12
  linear_combination hr

theorem publicBatchWrapper86_f2916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 55) = a (.wire 1 71) * a (.virt 347) := by
  have c11142 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.1
  have c11143 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.1
  have c11144 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.1
  have e_163_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_13
  simp only [← c11142, ← c11143, ← c11144] at e_163_13
  have hr := e_163_13
  linear_combination hr

theorem publicBatchWrapper86_f2917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 59) = a (.wire 1 71) * a (.virt 348) := by
  have c11145 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.1
  have c11146 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11147 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_163_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_14
  simp only [← c11145, ← c11146, ← c11147] at e_163_14
  have hr := e_163_14
  linear_combination hr

theorem publicBatchWrapper86_f2918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 63) = a (.wire 1 71) * a (.virt 349) := by
  have c11148 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11149 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11150 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_163_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_15
  simp only [← c11148, ← c11149, ← c11150] at e_163_15
  have hr := e_163_15
  linear_combination hr

theorem publicBatchWrapper86_f2919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 67) = a (.wire 1 71) * a (.virt 351) := by
  have c11151 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11152 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11153 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_163_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_16
  simp only [← c11151, ← c11152, ← c11153] at e_163_16
  have hr := e_163_16
  linear_combination hr

theorem publicBatchWrapper86_f2920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 71) = a (.wire 1 71) * a (.virt 352) := by
  have c11154 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11155 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11156 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_163_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_17
  simp only [← c11154, ← c11155, ← c11156] at e_163_17
  have hr := e_163_17
  linear_combination hr

theorem publicBatchWrapper86_f2921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 75) = a (.wire 1 71) * a (.virt 353) := by
  have c11157 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11158 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11159 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_163_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_18
  simp only [← c11157, ← c11158, ← c11159] at e_163_18
  have hr := e_163_18
  linear_combination hr

theorem publicBatchWrapper86_f2922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 163 79) = a (.wire 1 71) * a (.virt 354) := by
  have c11160 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11161 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11162 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_163_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row163 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_163_19
  simp only [← c11160, ← c11161, ← c11162] at e_163_19
  have hr := e_163_19
  linear_combination hr

theorem publicBatchWrapper86_f2923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 3) = a (.wire 1 71) * a (.virt 356) := by
  have c11163 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11164 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11165 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_164_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_0
  simp only [← c11163, ← c11164, ← c11165] at e_164_0
  have hr := e_164_0
  linear_combination hr

theorem publicBatchWrapper86_f2924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 7) = a (.wire 1 71) * a (.virt 357) := by
  have c11166 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11167 := (publicBatchWrapper86_copies348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11168 := (publicBatchWrapper86_copies349 a h).1
  have e_164_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_1
  simp only [← c11166, ← c11167, ← c11168] at e_164_1
  have hr := e_164_1
  linear_combination hr

theorem publicBatchWrapper86_f2925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 11) = a (.wire 1 71) * a (.virt 358) := by
  have c11169 := (publicBatchWrapper86_copies349 a h).2.1
  have c11170 := (publicBatchWrapper86_copies349 a h).2.2.1
  have c11171 := (publicBatchWrapper86_copies349 a h).2.2.2.1
  have e_164_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_2
  simp only [← c11169, ← c11170, ← c11171] at e_164_2
  have hr := e_164_2
  linear_combination hr

theorem publicBatchWrapper86_f2926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 15) = a (.wire 1 71) * a (.virt 359) := by
  have c11172 := (publicBatchWrapper86_copies349 a h).2.2.2.2.1
  have c11173 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.1
  have c11174 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.1
  have e_164_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_3
  simp only [← c11172, ← c11173, ← c11174] at e_164_3
  have hr := e_164_3
  linear_combination hr

theorem publicBatchWrapper86_f2927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 19) = a (.wire 1 71) * a (.virt 361) := by
  have c11175 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.1
  have c11176 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.1
  have c11177 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.1
  have e_164_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_4
  simp only [← c11175, ← c11176, ← c11177] at e_164_4
  have hr := e_164_4
  linear_combination hr

theorem publicBatchWrapper86_f2928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 23) = a (.wire 1 71) * a (.virt 362) := by
  have c11178 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11179 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11180 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_164_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_5
  simp only [← c11178, ← c11179, ← c11180] at e_164_5
  have hr := e_164_5
  linear_combination hr

theorem publicBatchWrapper86_f2929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 27) = a (.wire 1 71) * a (.virt 363) := by
  have c11181 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11182 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11183 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_164_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_6
  simp only [← c11181, ← c11182, ← c11183] at e_164_6
  have hr := e_164_6
  linear_combination hr

theorem publicBatchWrapper86_f2930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 31) = a (.wire 1 71) * a (.virt 364) := by
  have c11184 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11185 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11186 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_164_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_7
  simp only [← c11184, ← c11185, ← c11186] at e_164_7
  have hr := e_164_7
  linear_combination hr

theorem publicBatchWrapper86_f2931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 35) = a (.wire 1 71) * a (.virt 366) := by
  have c11187 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11188 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11189 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_164_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_8
  simp only [← c11187, ← c11188, ← c11189] at e_164_8
  have hr := e_164_8
  linear_combination hr

theorem publicBatchWrapper86_f2932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 39) = a (.wire 1 71) * a (.virt 367) := by
  have c11190 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11191 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11192 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_164_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_9
  simp only [← c11190, ← c11191, ← c11192] at e_164_9
  have hr := e_164_9
  linear_combination hr

theorem publicBatchWrapper86_f2933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 43) = a (.wire 1 71) * a (.virt 368) := by
  have c11193 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11194 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11195 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_164_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_10
  simp only [← c11193, ← c11194, ← c11195] at e_164_10
  have hr := e_164_10
  linear_combination hr

theorem publicBatchWrapper86_f2934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 47) = a (.wire 1 71) * a (.virt 369) := by
  have c11196 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11197 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11198 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_164_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_11
  simp only [← c11196, ← c11197, ← c11198] at e_164_11
  have hr := e_164_11
  linear_combination hr

theorem publicBatchWrapper86_f2935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 51) = a (.wire 3 27) * a (.virt 411) := by
  have c11199 := (publicBatchWrapper86_copies349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11200 := (publicBatchWrapper86_copies350 a h).1
  have c11201 := (publicBatchWrapper86_copies350 a h).2.1
  have e_164_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_12
  simp only [← c11199, ← c11200, ← c11201] at e_164_12
  have hr := e_164_12
  linear_combination hr

theorem publicBatchWrapper86_f2936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 55) = a (.wire 3 27) * a (.virt 412) := by
  have c11202 := (publicBatchWrapper86_copies350 a h).2.2.1
  have c11203 := (publicBatchWrapper86_copies350 a h).2.2.2.1
  have c11204 := (publicBatchWrapper86_copies350 a h).2.2.2.2.1
  have e_164_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_13
  simp only [← c11202, ← c11203, ← c11204] at e_164_13
  have hr := e_164_13
  linear_combination hr

theorem publicBatchWrapper86_f2937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 59) = a (.wire 3 27) * a (.virt 413) := by
  have c11205 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.1
  have c11206 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.1
  have c11207 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.1
  have e_164_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_14
  simp only [← c11205, ← c11206, ← c11207] at e_164_14
  have hr := e_164_14
  linear_combination hr

theorem publicBatchWrapper86_f2938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 63) = a (.wire 3 27) * a (.virt 414) := by
  have c11208 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.1
  have c11209 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.1
  have c11210 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_164_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_15
  simp only [← c11208, ← c11209, ← c11210] at e_164_15
  have hr := e_164_15
  linear_combination hr

theorem publicBatchWrapper86_f2939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 67) = a (.wire 3 27) * a (.virt 416) := by
  have c11211 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11212 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11213 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_164_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_16
  simp only [← c11211, ← c11212, ← c11213] at e_164_16
  have hr := e_164_16
  linear_combination hr

theorem publicBatchWrapper86_f2940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 71) = a (.wire 3 27) * a (.virt 417) := by
  have c11214 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11215 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11216 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_164_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_17
  simp only [← c11214, ← c11215, ← c11216] at e_164_17
  have hr := e_164_17
  linear_combination hr

theorem publicBatchWrapper86_f2941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 75) = a (.wire 3 27) * a (.virt 418) := by
  have c11217 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11218 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11219 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_164_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_18
  simp only [← c11217, ← c11218, ← c11219] at e_164_18
  have hr := e_164_18
  linear_combination hr

theorem publicBatchWrapper86_f2942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 164 79) = a (.wire 3 27) * a (.virt 419) := by
  have c11220 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11221 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11222 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_164_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row164 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_164_19
  simp only [← c11220, ← c11221, ← c11222] at e_164_19
  have hr := e_164_19
  linear_combination hr

theorem publicBatchWrapper86_f2943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 3) = a (.wire 3 27) * a (.virt 421) := by
  have c11223 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11224 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11225 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_165_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_0
  simp only [← c11223, ← c11224, ← c11225] at e_165_0
  have hr := e_165_0
  linear_combination hr

theorem publicBatchWrapper86_f2944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 7) = a (.wire 3 27) * a (.virt 422) := by
  have c11226 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11227 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11228 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_165_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_1
  simp only [← c11226, ← c11227, ← c11228] at e_165_1
  have hr := e_165_1
  linear_combination hr

theorem publicBatchWrapper86_f2945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 11) = a (.wire 3 27) * a (.virt 423) := by
  have c11229 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11230 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11231 := (publicBatchWrapper86_copies350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_165_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_2
  simp only [← c11229, ← c11230, ← c11231] at e_165_2
  have hr := e_165_2
  linear_combination hr

theorem publicBatchWrapper86_f2946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 15) = a (.wire 3 27) * a (.virt 424) := by
  have c11232 := (publicBatchWrapper86_copies351 a h).1
  have c11233 := (publicBatchWrapper86_copies351 a h).2.1
  have c11234 := (publicBatchWrapper86_copies351 a h).2.2.1
  have e_165_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_3
  simp only [← c11232, ← c11233, ← c11234] at e_165_3
  have hr := e_165_3
  linear_combination hr

theorem publicBatchWrapper86_f2947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 19) = a (.wire 3 27) * a (.virt 426) := by
  have c11235 := (publicBatchWrapper86_copies351 a h).2.2.2.1
  have c11236 := (publicBatchWrapper86_copies351 a h).2.2.2.2.1
  have c11237 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.1
  have e_165_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_4
  simp only [← c11235, ← c11236, ← c11237] at e_165_4
  have hr := e_165_4
  linear_combination hr

theorem publicBatchWrapper86_f2948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 23) = a (.wire 3 27) * a (.virt 427) := by
  have c11238 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.1
  have c11239 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.1
  have c11240 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.1
  have e_165_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_5
  simp only [← c11238, ← c11239, ← c11240] at e_165_5
  have hr := e_165_5
  linear_combination hr

theorem publicBatchWrapper86_f2949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 27) = a (.wire 3 27) * a (.virt 428) := by
  have c11241 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.1
  have c11242 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11243 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_165_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_6
  simp only [← c11241, ← c11242, ← c11243] at e_165_6
  have hr := e_165_6
  linear_combination hr

theorem publicBatchWrapper86_f2950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 31) = a (.wire 3 27) * a (.virt 429) := by
  have c11244 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11245 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11246 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_165_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_7
  simp only [← c11244, ← c11245, ← c11246] at e_165_7
  have hr := e_165_7
  linear_combination hr

theorem publicBatchWrapper86_f2951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 35) = a (.wire 3 27) * a (.virt 431) := by
  have c11247 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11248 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11249 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_165_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_8
  simp only [← c11247, ← c11248, ← c11249] at e_165_8
  have hr := e_165_8
  linear_combination hr

theorem publicBatchWrapper86_f2952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 39) = a (.wire 3 27) * a (.virt 432) := by
  have c11250 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11251 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11252 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_165_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_9
  simp only [← c11250, ← c11251, ← c11252] at e_165_9
  have hr := e_165_9
  linear_combination hr

theorem publicBatchWrapper86_f2953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 43) = a (.wire 3 27) * a (.virt 433) := by
  have c11253 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11254 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11255 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_165_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_10
  simp only [← c11253, ← c11254, ← c11255] at e_165_10
  have hr := e_165_10
  linear_combination hr

theorem publicBatchWrapper86_f2954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 47) = a (.wire 3 27) * a (.virt 434) := by
  have c11256 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11257 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11258 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_165_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_11
  simp only [← c11256, ← c11257, ← c11258] at e_165_11
  have hr := e_165_11
  linear_combination hr

theorem publicBatchWrapper86_f2955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 51) = a (.wire 3 27) * a (.virt 436) := by
  have c11259 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11260 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11261 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_165_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_12
  simp only [← c11259, ← c11260, ← c11261] at e_165_12
  have hr := e_165_12
  linear_combination hr

theorem publicBatchWrapper86_f2956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 55) = a (.wire 3 27) * a (.virt 437) := by
  have c11262 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11263 := (publicBatchWrapper86_copies351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11264 := (publicBatchWrapper86_copies352 a h).1
  have e_165_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_13
  simp only [← c11262, ← c11263, ← c11264] at e_165_13
  have hr := e_165_13
  linear_combination hr

theorem publicBatchWrapper86_f2957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 59) = a (.wire 3 27) * a (.virt 438) := by
  have c11265 := (publicBatchWrapper86_copies352 a h).2.1
  have c11266 := (publicBatchWrapper86_copies352 a h).2.2.1
  have c11267 := (publicBatchWrapper86_copies352 a h).2.2.2.1
  have e_165_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_14
  simp only [← c11265, ← c11266, ← c11267] at e_165_14
  have hr := e_165_14
  linear_combination hr

theorem publicBatchWrapper86_f2958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 63) = a (.wire 3 27) * a (.virt 439) := by
  have c11268 := (publicBatchWrapper86_copies352 a h).2.2.2.2.1
  have c11269 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.1
  have c11270 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.1
  have e_165_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_15
  simp only [← c11268, ← c11269, ← c11270] at e_165_15
  have hr := e_165_15
  linear_combination hr

theorem publicBatchWrapper86_f2959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 67) = a (.wire 3 27) * a (.virt 441) := by
  have c11271 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.1
  have c11272 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.1
  have c11273 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.1
  have e_165_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_16
  simp only [← c11271, ← c11272, ← c11273] at e_165_16
  have hr := e_165_16
  linear_combination hr

theorem publicBatchWrapper86_f2960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 71) = a (.wire 3 27) * a (.virt 442) := by
  have c11274 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11275 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11276 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_165_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_17
  simp only [← c11274, ← c11275, ← c11276] at e_165_17
  have hr := e_165_17
  linear_combination hr

theorem publicBatchWrapper86_f2961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 75) = a (.wire 3 27) * a (.virt 443) := by
  have c11277 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11278 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11279 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_165_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_18
  simp only [← c11277, ← c11278, ← c11279] at e_165_18
  have hr := e_165_18
  linear_combination hr

theorem publicBatchWrapper86_f2962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 79) = a (.wire 3 27) * a (.virt 444) := by
  have c11280 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11281 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11282 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_165_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row165 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_165_19
  simp only [← c11280, ← c11281, ← c11282] at e_165_19
  have hr := e_165_19
  linear_combination hr

theorem publicBatchWrapper86_f2963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 3) = a (.wire 3 27) * a (.virt 446) := by
  have c11283 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11284 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11285 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_166_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_0
  simp only [← c11283, ← c11284, ← c11285] at e_166_0
  have hr := e_166_0
  linear_combination hr

theorem publicBatchWrapper86_f2964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 7) = a (.wire 3 27) * a (.virt 447) := by
  have c11286 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11287 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11288 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_166_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_1
  simp only [← c11286, ← c11287, ← c11288] at e_166_1
  have hr := e_166_1
  linear_combination hr

theorem publicBatchWrapper86_f2965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 11) = a (.wire 3 27) * a (.virt 448) := by
  have c11289 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11290 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11291 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_166_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_2
  simp only [← c11289, ← c11290, ← c11291] at e_166_2
  have hr := e_166_2
  linear_combination hr

theorem publicBatchWrapper86_f2966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 15) = a (.wire 3 27) * a (.virt 449) := by
  have c11292 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11293 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11294 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_166_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_3
  simp only [← c11292, ← c11293, ← c11294] at e_166_3
  have hr := e_166_3
  linear_combination hr

theorem publicBatchWrapper86_f2967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 19) = a (.wire 3 27) * a (.virt 451) := by
  have c11295 := (publicBatchWrapper86_copies352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11296 := (publicBatchWrapper86_copies353 a h).1
  have c11297 := (publicBatchWrapper86_copies353 a h).2.1
  have e_166_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_4
  simp only [← c11295, ← c11296, ← c11297] at e_166_4
  have hr := e_166_4
  linear_combination hr

theorem publicBatchWrapper86_f2968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 23) = a (.wire 3 27) * a (.virt 452) := by
  have c11298 := (publicBatchWrapper86_copies353 a h).2.2.1
  have c11299 := (publicBatchWrapper86_copies353 a h).2.2.2.1
  have c11300 := (publicBatchWrapper86_copies353 a h).2.2.2.2.1
  have e_166_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_5
  simp only [← c11298, ← c11299, ← c11300] at e_166_5
  have hr := e_166_5
  linear_combination hr

theorem publicBatchWrapper86_f2969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 27) = a (.wire 3 27) * a (.virt 453) := by
  have c11301 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.1
  have c11302 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.1
  have c11303 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.1
  have e_166_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_6
  simp only [← c11301, ← c11302, ← c11303] at e_166_6
  have hr := e_166_6
  linear_combination hr

theorem publicBatchWrapper86_f2970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 31) = a (.wire 3 27) * a (.virt 454) := by
  have c11304 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.1
  have c11305 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.1
  have c11306 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_166_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_7
  simp only [← c11304, ← c11305, ← c11306] at e_166_7
  have hr := e_166_7
  linear_combination hr

theorem publicBatchWrapper86_f2971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 35) = a (.wire 3 27) * a (.virt 456) := by
  have c11307 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11308 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11309 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_166_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_8
  simp only [← c11307, ← c11308, ← c11309] at e_166_8
  have hr := e_166_8
  linear_combination hr

theorem publicBatchWrapper86_f2972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 39) = a (.wire 3 27) * a (.virt 457) := by
  have c11310 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11311 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11312 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_166_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_9
  simp only [← c11310, ← c11311, ← c11312] at e_166_9
  have hr := e_166_9
  linear_combination hr

theorem publicBatchWrapper86_f2973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 43) = a (.wire 3 27) * a (.virt 458) := by
  have c11313 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11314 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11315 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_166_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_10
  simp only [← c11313, ← c11314, ← c11315] at e_166_10
  have hr := e_166_10
  linear_combination hr

theorem publicBatchWrapper86_f2974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 47) = a (.wire 3 27) * a (.virt 459) := by
  have c11316 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11317 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11318 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_166_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_11
  simp only [← c11316, ← c11317, ← c11318] at e_166_11
  have hr := e_166_11
  linear_combination hr

theorem publicBatchWrapper86_f2975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 51) = a (.wire 3 27) * a (.virt 461) := by
  have c11319 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11320 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11321 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_166_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_12
  simp only [← c11319, ← c11320, ← c11321] at e_166_12
  have hr := e_166_12
  linear_combination hr

theorem publicBatchWrapper86_f2976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 55) = a (.wire 3 27) * a (.virt 462) := by
  have c11322 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11323 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11324 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_166_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_13
  simp only [← c11322, ← c11323, ← c11324] at e_166_13
  have hr := e_166_13
  linear_combination hr

theorem publicBatchWrapper86_f2977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 59) = a (.wire 3 27) * a (.virt 463) := by
  have c11325 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11326 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11327 := (publicBatchWrapper86_copies353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_166_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_14
  simp only [← c11325, ← c11326, ← c11327] at e_166_14
  have hr := e_166_14
  linear_combination hr

theorem publicBatchWrapper86_f2978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 63) = a (.wire 3 27) * a (.virt 464) := by
  have c11328 := (publicBatchWrapper86_copies354 a h).1
  have c11329 := (publicBatchWrapper86_copies354 a h).2.1
  have c11330 := (publicBatchWrapper86_copies354 a h).2.2.1
  have e_166_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_15
  simp only [← c11328, ← c11329, ← c11330] at e_166_15
  have hr := e_166_15
  linear_combination hr

theorem publicBatchWrapper86_f2979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 67) = a (.wire 3 27) * a (.virt 466) := by
  have c11331 := (publicBatchWrapper86_copies354 a h).2.2.2.1
  have c11332 := (publicBatchWrapper86_copies354 a h).2.2.2.2.1
  have c11333 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.1
  have e_166_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_16
  simp only [← c11331, ← c11332, ← c11333] at e_166_16
  have hr := e_166_16
  linear_combination hr

theorem publicBatchWrapper86_f2980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 71) = a (.wire 3 27) * a (.virt 467) := by
  have c11334 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.1
  have c11335 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.1
  have c11336 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.1
  have e_166_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_17
  simp only [← c11334, ← c11335, ← c11336] at e_166_17
  have hr := e_166_17
  linear_combination hr

theorem publicBatchWrapper86_f2981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 75) = a (.wire 3 27) * a (.virt 468) := by
  have c11337 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.1
  have c11338 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11339 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_166_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_18
  simp only [← c11337, ← c11338, ← c11339] at e_166_18
  have hr := e_166_18
  linear_combination hr

theorem publicBatchWrapper86_f2982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 166 79) = a (.wire 3 27) * a (.virt 469) := by
  have c11340 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11341 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11342 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_166_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row166 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_166_19
  simp only [← c11340, ← c11341, ← c11342] at e_166_19
  have hr := e_166_19
  linear_combination hr

theorem publicBatchWrapper86_f2983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 3) = a (.wire 3 27) * a (.virt 471) := by
  have c11343 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11344 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11345 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_167_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_0
  simp only [← c11343, ← c11344, ← c11345] at e_167_0
  have hr := e_167_0
  linear_combination hr

theorem publicBatchWrapper86_f2984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 7) = a (.wire 3 27) * a (.virt 472) := by
  have c11346 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11347 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11348 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_167_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_1
  simp only [← c11346, ← c11347, ← c11348] at e_167_1
  have hr := e_167_1
  linear_combination hr

theorem publicBatchWrapper86_f2985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 11) = a (.wire 3 27) * a (.virt 473) := by
  have c11349 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11350 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11351 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_167_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_2
  simp only [← c11349, ← c11350, ← c11351] at e_167_2
  have hr := e_167_2
  linear_combination hr

theorem publicBatchWrapper86_f2986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 15) = a (.wire 3 27) * a (.virt 474) := by
  have c11352 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11353 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11354 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_167_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_3
  simp only [← c11352, ← c11353, ← c11354] at e_167_3
  have hr := e_167_3
  linear_combination hr

theorem publicBatchWrapper86_f2987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 19) = a (.wire 3 27) * a (.virt 476) := by
  have c11355 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11356 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11357 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_167_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_4
  simp only [← c11355, ← c11356, ← c11357] at e_167_4
  have hr := e_167_4
  linear_combination hr

theorem publicBatchWrapper86_f2988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 23) = a (.wire 3 27) * a (.virt 477) := by
  have c11358 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11359 := (publicBatchWrapper86_copies354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11360 := (publicBatchWrapper86_copies355 a h).1
  have e_167_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_5
  simp only [← c11358, ← c11359, ← c11360] at e_167_5
  have hr := e_167_5
  linear_combination hr

theorem publicBatchWrapper86_f2989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 27) = a (.wire 3 27) * a (.virt 478) := by
  have c11361 := (publicBatchWrapper86_copies355 a h).2.1
  have c11362 := (publicBatchWrapper86_copies355 a h).2.2.1
  have c11363 := (publicBatchWrapper86_copies355 a h).2.2.2.1
  have e_167_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_6
  simp only [← c11361, ← c11362, ← c11363] at e_167_6
  have hr := e_167_6
  linear_combination hr

theorem publicBatchWrapper86_f2990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 31) = a (.wire 3 27) * a (.virt 479) := by
  have c11364 := (publicBatchWrapper86_copies355 a h).2.2.2.2.1
  have c11365 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.1
  have c11366 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.1
  have e_167_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_7
  simp only [← c11364, ← c11365, ← c11366] at e_167_7
  have hr := e_167_7
  linear_combination hr

theorem publicBatchWrapper86_f2991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 35) = a (.wire 3 27) * a (.virt 481) := by
  have c11367 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.1
  have c11368 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.1
  have c11369 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.1
  have e_167_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_8
  simp only [← c11367, ← c11368, ← c11369] at e_167_8
  have hr := e_167_8
  linear_combination hr

theorem publicBatchWrapper86_f2992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 39) = a (.wire 3 27) * a (.virt 482) := by
  have c11370 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11371 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11372 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_167_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_9
  simp only [← c11370, ← c11371, ← c11372] at e_167_9
  have hr := e_167_9
  linear_combination hr

theorem publicBatchWrapper86_f2993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 43) = a (.wire 3 27) * a (.virt 483) := by
  have c11373 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11374 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11375 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_167_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_10
  simp only [← c11373, ← c11374, ← c11375] at e_167_10
  have hr := e_167_10
  linear_combination hr

theorem publicBatchWrapper86_f2994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 47) = a (.wire 3 27) * a (.virt 484) := by
  have c11376 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11377 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11378 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_167_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_11
  simp only [← c11376, ← c11377, ← c11378] at e_167_11
  have hr := e_167_11
  linear_combination hr

theorem publicBatchWrapper86_f2995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 51) = a (.wire 3 27) * a (.virt 486) := by
  have c11379 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11380 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11381 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_167_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_12
  simp only [← c11379, ← c11380, ← c11381] at e_167_12
  have hr := e_167_12
  linear_combination hr

theorem publicBatchWrapper86_f2996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 55) = a (.wire 3 27) * a (.virt 487) := by
  have c11382 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11383 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11384 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_167_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_13
  simp only [← c11382, ← c11383, ← c11384] at e_167_13
  have hr := e_167_13
  linear_combination hr

theorem publicBatchWrapper86_f2997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 59) = a (.wire 3 27) * a (.virt 488) := by
  have c11385 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11386 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11387 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_167_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_14
  simp only [← c11385, ← c11386, ← c11387] at e_167_14
  have hr := e_167_14
  linear_combination hr

theorem publicBatchWrapper86_f2998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 63) = a (.wire 3 27) * a (.virt 489) := by
  have c11388 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11389 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11390 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_167_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_15
  simp only [← c11388, ← c11389, ← c11390] at e_167_15
  have hr := e_167_15
  linear_combination hr

theorem publicBatchWrapper86_f2999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 67) = a (.wire 3 27) * a (.virt 491) := by
  have c11391 := (publicBatchWrapper86_copies355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11392 := (publicBatchWrapper86_copies356 a h).1
  have c11393 := (publicBatchWrapper86_copies356 a h).2.1
  have e_167_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_16
  simp only [← c11391, ← c11392, ← c11393] at e_167_16
  have hr := e_167_16
  linear_combination hr

theorem publicBatchWrapper86_f3000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 71) = a (.wire 3 27) * a (.virt 492) := by
  have c11394 := (publicBatchWrapper86_copies356 a h).2.2.1
  have c11395 := (publicBatchWrapper86_copies356 a h).2.2.2.1
  have c11396 := (publicBatchWrapper86_copies356 a h).2.2.2.2.1
  have e_167_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_17
  simp only [← c11394, ← c11395, ← c11396] at e_167_17
  have hr := e_167_17
  linear_combination hr

theorem publicBatchWrapper86_f3001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 75) = a (.wire 3 27) * a (.virt 493) := by
  have c11397 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.1
  have c11398 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.1
  have c11399 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.1
  have e_167_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_18
  simp only [← c11397, ← c11398, ← c11399] at e_167_18
  have hr := e_167_18
  linear_combination hr

theorem publicBatchWrapper86_f3002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 167 79) = a (.wire 3 27) * a (.virt 494) := by
  have c11400 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.1
  have c11401 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.1
  have c11402 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_167_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row167 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_167_19
  simp only [← c11400, ← c11401, ← c11402] at e_167_19
  have hr := e_167_19
  linear_combination hr

theorem publicBatchWrapper86_f3003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 3) = a (.wire 3 27) * a (.virt 496) := by
  have c11403 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11404 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11405 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_168_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_0
  simp only [← c11403, ← c11404, ← c11405] at e_168_0
  have hr := e_168_0
  linear_combination hr

theorem publicBatchWrapper86_f3004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 7) = a (.wire 3 27) * a (.virt 497) := by
  have c11406 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11407 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11408 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_168_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_1
  simp only [← c11406, ← c11407, ← c11408] at e_168_1
  have hr := e_168_1
  linear_combination hr

theorem publicBatchWrapper86_f3005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 11) = a (.wire 3 27) * a (.virt 498) := by
  have c11409 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11410 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11411 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_168_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_2
  simp only [← c11409, ← c11410, ← c11411] at e_168_2
  have hr := e_168_2
  linear_combination hr

theorem publicBatchWrapper86_f3006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 15) = a (.wire 3 27) * a (.virt 499) := by
  have c11412 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11413 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11414 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_168_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_3
  simp only [← c11412, ← c11413, ← c11414] at e_168_3
  have hr := e_168_3
  linear_combination hr

theorem publicBatchWrapper86_f3007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 19) = a (.wire 3 27) * a (.virt 501) := by
  have c11415 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11416 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11417 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_168_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_4
  simp only [← c11415, ← c11416, ← c11417] at e_168_4
  have hr := e_168_4
  linear_combination hr

theorem publicBatchWrapper86_f3008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 23) = a (.wire 3 27) * a (.virt 502) := by
  have c11418 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11419 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11420 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_168_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_5
  simp only [← c11418, ← c11419, ← c11420] at e_168_5
  have hr := e_168_5
  linear_combination hr

theorem publicBatchWrapper86_f3009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 27) = a (.wire 3 27) * a (.virt 503) := by
  have c11421 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11422 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11423 := (publicBatchWrapper86_copies356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_168_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_6
  simp only [← c11421, ← c11422, ← c11423] at e_168_6
  have hr := e_168_6
  linear_combination hr

theorem publicBatchWrapper86_f3010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 31) = a (.wire 3 27) * a (.virt 504) := by
  have c11424 := (publicBatchWrapper86_copies357 a h).1
  have c11425 := (publicBatchWrapper86_copies357 a h).2.1
  have c11426 := (publicBatchWrapper86_copies357 a h).2.2.1
  have e_168_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_7
  simp only [← c11424, ← c11425, ← c11426] at e_168_7
  have hr := e_168_7
  linear_combination hr

theorem publicBatchWrapper86_f3011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 35) = a (.wire 3 27) * a (.virt 506) := by
  have c11427 := (publicBatchWrapper86_copies357 a h).2.2.2.1
  have c11428 := (publicBatchWrapper86_copies357 a h).2.2.2.2.1
  have c11429 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.1
  have e_168_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_8
  simp only [← c11427, ← c11428, ← c11429] at e_168_8
  have hr := e_168_8
  linear_combination hr

theorem publicBatchWrapper86_f3012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 39) = a (.wire 3 27) * a (.virt 507) := by
  have c11430 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.1
  have c11431 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.1
  have c11432 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.1
  have e_168_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_9
  simp only [← c11430, ← c11431, ← c11432] at e_168_9
  have hr := e_168_9
  linear_combination hr

theorem publicBatchWrapper86_f3013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 43) = a (.wire 3 27) * a (.virt 508) := by
  have c11433 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.1
  have c11434 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11435 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_168_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_10
  simp only [← c11433, ← c11434, ← c11435] at e_168_10
  have hr := e_168_10
  linear_combination hr

theorem publicBatchWrapper86_f3014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 47) = a (.wire 3 27) * a (.virt 509) := by
  have c11436 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11437 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11438 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_168_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_11
  simp only [← c11436, ← c11437, ← c11438] at e_168_11
  have hr := e_168_11
  linear_combination hr

theorem publicBatchWrapper86_f3015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 51) = a (.wire 3 27) * a (.virt 511) := by
  have c11439 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11440 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11441 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_168_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_12
  simp only [← c11439, ← c11440, ← c11441] at e_168_12
  have hr := e_168_12
  linear_combination hr

theorem publicBatchWrapper86_f3016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 55) = a (.wire 3 27) * a (.virt 512) := by
  have c11442 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11443 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11444 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_168_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_13
  simp only [← c11442, ← c11443, ← c11444] at e_168_13
  have hr := e_168_13
  linear_combination hr

theorem publicBatchWrapper86_f3017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 59) = a (.wire 3 27) * a (.virt 513) := by
  have c11445 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11446 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11447 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_168_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_14
  simp only [← c11445, ← c11446, ← c11447] at e_168_14
  have hr := e_168_14
  linear_combination hr

theorem publicBatchWrapper86_f3018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 63) = a (.wire 3 27) * a (.virt 514) := by
  have c11448 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11449 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11450 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_168_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_15
  simp only [← c11448, ← c11449, ← c11450] at e_168_15
  have hr := e_168_15
  linear_combination hr

theorem publicBatchWrapper86_f3019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 67) = a (.wire 3 27) * a (.virt 516) := by
  have c11451 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11452 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11453 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_168_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_16
  simp only [← c11451, ← c11452, ← c11453] at e_168_16
  have hr := e_168_16
  linear_combination hr

theorem publicBatchWrapper86_f3020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 71) = a (.wire 3 27) * a (.virt 517) := by
  have c11454 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11455 := (publicBatchWrapper86_copies357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11456 := (publicBatchWrapper86_copies358 a h).1
  have e_168_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_17
  simp only [← c11454, ← c11455, ← c11456] at e_168_17
  have hr := e_168_17
  linear_combination hr

theorem publicBatchWrapper86_f3021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 75) = a (.wire 3 27) * a (.virt 518) := by
  have c11457 := (publicBatchWrapper86_copies358 a h).2.1
  have c11458 := (publicBatchWrapper86_copies358 a h).2.2.1
  have c11459 := (publicBatchWrapper86_copies358 a h).2.2.2.1
  have e_168_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_18
  simp only [← c11457, ← c11458, ← c11459] at e_168_18
  have hr := e_168_18
  linear_combination hr

theorem publicBatchWrapper86_f3022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 168 79) = a (.wire 3 27) * a (.virt 519) := by
  have c11460 := (publicBatchWrapper86_copies358 a h).2.2.2.2.1
  have c11461 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.1
  have c11462 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.1
  have e_168_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row168 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_168_19
  simp only [← c11460, ← c11461, ← c11462] at e_168_19
  have hr := e_168_19
  linear_combination hr

theorem publicBatchWrapper86_f3023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 3) = a (.wire 3 27) * a (.virt 521) := by
  have c11463 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.1
  have c11464 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.1
  have c11465 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.1
  have e_169_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_0
  simp only [← c11463, ← c11464, ← c11465] at e_169_0
  have hr := e_169_0
  linear_combination hr

theorem publicBatchWrapper86_f3024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 7) = a (.wire 3 27) * a (.virt 522) := by
  have c11466 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11467 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11468 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_169_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_1
  simp only [← c11466, ← c11467, ← c11468] at e_169_1
  have hr := e_169_1
  linear_combination hr

theorem publicBatchWrapper86_f3025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 11) = a (.wire 3 27) * a (.virt 523) := by
  have c11469 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11470 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11471 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_169_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_2
  simp only [← c11469, ← c11470, ← c11471] at e_169_2
  have hr := e_169_2
  linear_combination hr

theorem publicBatchWrapper86_f3026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 15) = a (.wire 3 27) * a (.virt 524) := by
  have c11472 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11473 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11474 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_169_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_3
  simp only [← c11472, ← c11473, ← c11474] at e_169_3
  have hr := e_169_3
  linear_combination hr

theorem publicBatchWrapper86_f3027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 19) = a (.wire 3 27) * a (.virt 526) := by
  have c11475 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11476 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11477 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_169_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_4
  simp only [← c11475, ← c11476, ← c11477] at e_169_4
  have hr := e_169_4
  linear_combination hr

theorem publicBatchWrapper86_f3028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 23) = a (.wire 3 27) * a (.virt 527) := by
  have c11478 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11479 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11480 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_169_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_5
  simp only [← c11478, ← c11479, ← c11480] at e_169_5
  have hr := e_169_5
  linear_combination hr

theorem publicBatchWrapper86_f3029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 27) = a (.wire 3 27) * a (.virt 528) := by
  have c11481 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11482 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11483 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_169_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_6
  simp only [← c11481, ← c11482, ← c11483] at e_169_6
  have hr := e_169_6
  linear_combination hr

theorem publicBatchWrapper86_f3030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 31) = a (.wire 3 27) * a (.virt 529) := by
  have c11484 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11485 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11486 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_169_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_7
  simp only [← c11484, ← c11485, ← c11486] at e_169_7
  have hr := e_169_7
  linear_combination hr

theorem publicBatchWrapper86_f3031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 35) = a (.wire 3 27) * a (.virt 531) := by
  have c11487 := (publicBatchWrapper86_copies358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11488 := (publicBatchWrapper86_copies359 a h).1
  have c11489 := (publicBatchWrapper86_copies359 a h).2.1
  have e_169_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_8
  simp only [← c11487, ← c11488, ← c11489] at e_169_8
  have hr := e_169_8
  linear_combination hr

theorem publicBatchWrapper86_f3032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 39) = a (.wire 3 27) * a (.virt 532) := by
  have c11490 := (publicBatchWrapper86_copies359 a h).2.2.1
  have c11491 := (publicBatchWrapper86_copies359 a h).2.2.2.1
  have c11492 := (publicBatchWrapper86_copies359 a h).2.2.2.2.1
  have e_169_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_9
  simp only [← c11490, ← c11491, ← c11492] at e_169_9
  have hr := e_169_9
  linear_combination hr

theorem publicBatchWrapper86_f3033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 43) = a (.wire 3 27) * a (.virt 533) := by
  have c11493 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.1
  have c11494 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.1
  have c11495 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.1
  have e_169_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_10
  simp only [← c11493, ← c11494, ← c11495] at e_169_10
  have hr := e_169_10
  linear_combination hr

theorem publicBatchWrapper86_f3034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 47) = a (.wire 3 27) * a (.virt 534) := by
  have c11496 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.1
  have c11497 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.1
  have c11498 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_169_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_11
  simp only [← c11496, ← c11497, ← c11498] at e_169_11
  have hr := e_169_11
  linear_combination hr

theorem publicBatchWrapper86_f3035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 51) = a (.wire 3 27) * a (.virt 536) := by
  have c11499 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11500 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11501 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_169_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_12
  simp only [← c11499, ← c11500, ← c11501] at e_169_12
  have hr := e_169_12
  linear_combination hr

theorem publicBatchWrapper86_f3036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 55) = a (.wire 3 27) * a (.virt 537) := by
  have c11502 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11503 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11504 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_169_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_13
  simp only [← c11502, ← c11503, ← c11504] at e_169_13
  have hr := e_169_13
  linear_combination hr

theorem publicBatchWrapper86_f3037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 59) = a (.wire 3 27) * a (.virt 538) := by
  have c11505 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11506 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11507 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_169_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_14
  simp only [← c11505, ← c11506, ← c11507] at e_169_14
  have hr := e_169_14
  linear_combination hr

theorem publicBatchWrapper86_f3038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 63) = a (.wire 3 27) * a (.virt 539) := by
  have c11508 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11509 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11510 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_169_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_15
  simp only [← c11508, ← c11509, ← c11510] at e_169_15
  have hr := e_169_15
  linear_combination hr

theorem publicBatchWrapper86_f3039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 67) = a (.wire 3 27) * a (.virt 541) := by
  have c11511 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11512 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11513 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_169_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_16
  simp only [← c11511, ← c11512, ← c11513] at e_169_16
  have hr := e_169_16
  linear_combination hr

theorem publicBatchWrapper86_f3040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 71) = a (.wire 3 27) * a (.virt 542) := by
  have c11514 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11515 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11516 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_169_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_17
  simp only [← c11514, ← c11515, ← c11516] at e_169_17
  have hr := e_169_17
  linear_combination hr

theorem publicBatchWrapper86_f3041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 75) = a (.wire 3 27) * a (.virt 543) := by
  have c11517 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11518 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11519 := (publicBatchWrapper86_copies359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_169_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_18
  simp only [← c11517, ← c11518, ← c11519] at e_169_18
  have hr := e_169_18
  linear_combination hr

theorem publicBatchWrapper86_f3042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 169 79) = a (.wire 3 27) * a (.virt 544) := by
  have c11520 := (publicBatchWrapper86_copies360 a h).1
  have c11521 := (publicBatchWrapper86_copies360 a h).2.1
  have c11522 := (publicBatchWrapper86_copies360 a h).2.2.1
  have e_169_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row169 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_169_19
  simp only [← c11520, ← c11521, ← c11522] at e_169_19
  have hr := e_169_19
  linear_combination hr

theorem publicBatchWrapper86_f3043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 3) = a (.wire 3 27) * a (.virt 546) := by
  have c11523 := (publicBatchWrapper86_copies360 a h).2.2.2.1
  have c11524 := (publicBatchWrapper86_copies360 a h).2.2.2.2.1
  have c11525 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.1
  have e_170_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_0
  simp only [← c11523, ← c11524, ← c11525] at e_170_0
  have hr := e_170_0
  linear_combination hr

theorem publicBatchWrapper86_f3044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 7) = a (.wire 3 27) * a (.virt 547) := by
  have c11526 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.1
  have c11527 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.1
  have c11528 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.1
  have e_170_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_1
  simp only [← c11526, ← c11527, ← c11528] at e_170_1
  have hr := e_170_1
  linear_combination hr

theorem publicBatchWrapper86_f3045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 11) = a (.wire 3 27) * a (.virt 548) := by
  have c11529 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.1
  have c11530 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11531 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_170_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_2
  simp only [← c11529, ← c11530, ← c11531] at e_170_2
  have hr := e_170_2
  linear_combination hr

theorem publicBatchWrapper86_f3046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 15) = a (.wire 3 27) * a (.virt 549) := by
  have c11532 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11533 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11534 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_170_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_3
  simp only [← c11532, ← c11533, ← c11534] at e_170_3
  have hr := e_170_3
  linear_combination hr

theorem publicBatchWrapper86_f3047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 19) = a (.wire 3 27) * a (.virt 551) := by
  have c11535 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11536 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11537 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_170_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_4
  simp only [← c11535, ← c11536, ← c11537] at e_170_4
  have hr := e_170_4
  linear_combination hr

theorem publicBatchWrapper86_f3048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 23) = a (.wire 3 27) * a (.virt 552) := by
  have c11538 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11539 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11540 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_170_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_5
  simp only [← c11538, ← c11539, ← c11540] at e_170_5
  have hr := e_170_5
  linear_combination hr

theorem publicBatchWrapper86_f3049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 27) = a (.wire 3 27) * a (.virt 553) := by
  have c11541 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11542 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11543 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_170_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_6
  simp only [← c11541, ← c11542, ← c11543] at e_170_6
  have hr := e_170_6
  linear_combination hr

theorem publicBatchWrapper86_f3050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 31) = a (.wire 3 27) * a (.virt 554) := by
  have c11544 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11545 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11546 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_170_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_7
  simp only [← c11544, ← c11545, ← c11546] at e_170_7
  have hr := e_170_7
  linear_combination hr

theorem publicBatchWrapper86_f3051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 35) = a (.wire 3 27) * a (.virt 556) := by
  have c11547 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11548 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11549 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_170_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_8
  simp only [← c11547, ← c11548, ← c11549] at e_170_8
  have hr := e_170_8
  linear_combination hr

theorem publicBatchWrapper86_f3052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 39) = a (.wire 3 27) * a (.virt 557) := by
  have c11550 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11551 := (publicBatchWrapper86_copies360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11552 := (publicBatchWrapper86_copies361 a h).1
  have e_170_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_9
  simp only [← c11550, ← c11551, ← c11552] at e_170_9
  have hr := e_170_9
  linear_combination hr

theorem publicBatchWrapper86_f3053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 43) = a (.wire 3 27) * a (.virt 558) := by
  have c11553 := (publicBatchWrapper86_copies361 a h).2.1
  have c11554 := (publicBatchWrapper86_copies361 a h).2.2.1
  have c11555 := (publicBatchWrapper86_copies361 a h).2.2.2.1
  have e_170_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_10
  simp only [← c11553, ← c11554, ← c11555] at e_170_10
  have hr := e_170_10
  linear_combination hr

theorem publicBatchWrapper86_f3054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 47) = a (.wire 3 27) * a (.virt 559) := by
  have c11556 := (publicBatchWrapper86_copies361 a h).2.2.2.2.1
  have c11557 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.1
  have c11558 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.1
  have e_170_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_11
  simp only [← c11556, ← c11557, ← c11558] at e_170_11
  have hr := e_170_11
  linear_combination hr

theorem publicBatchWrapper86_f3055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 51) = a (.wire 3 27) * a (.virt 561) := by
  have c11559 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.1
  have c11560 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.1
  have c11561 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.1
  have e_170_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_12
  simp only [← c11559, ← c11560, ← c11561] at e_170_12
  have hr := e_170_12
  linear_combination hr

theorem publicBatchWrapper86_f3056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 55) = a (.wire 3 27) * a (.virt 562) := by
  have c11562 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11563 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11564 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_170_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_13
  simp only [← c11562, ← c11563, ← c11564] at e_170_13
  have hr := e_170_13
  linear_combination hr

theorem publicBatchWrapper86_f3057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 59) = a (.wire 3 27) * a (.virt 563) := by
  have c11565 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11566 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11567 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_170_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_14
  simp only [← c11565, ← c11566, ← c11567] at e_170_14
  have hr := e_170_14
  linear_combination hr

theorem publicBatchWrapper86_f3058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 63) = a (.wire 3 27) * a (.virt 564) := by
  have c11568 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11569 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11570 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_170_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_15
  simp only [← c11568, ← c11569, ← c11570] at e_170_15
  have hr := e_170_15
  linear_combination hr

theorem publicBatchWrapper86_f3059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 67) = a (.wire 3 27) * a (.virt 566) := by
  have c11571 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11572 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11573 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_170_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_16
  simp only [← c11571, ← c11572, ← c11573] at e_170_16
  have hr := e_170_16
  linear_combination hr

theorem publicBatchWrapper86_f3060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 71) = a (.wire 3 27) * a (.virt 567) := by
  have c11574 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11575 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11576 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_170_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_17
  simp only [← c11574, ← c11575, ← c11576] at e_170_17
  have hr := e_170_17
  linear_combination hr

theorem publicBatchWrapper86_f3061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 75) = a (.wire 3 27) * a (.virt 568) := by
  have c11577 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11578 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11579 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_170_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_18
  simp only [← c11577, ← c11578, ← c11579] at e_170_18
  have hr := e_170_18
  linear_combination hr

theorem publicBatchWrapper86_f3062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 170 79) = a (.wire 3 27) * a (.virt 569) := by
  have c11580 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11581 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11582 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_170_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row170 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_170_19
  simp only [← c11580, ← c11581, ← c11582] at e_170_19
  have hr := e_170_19
  linear_combination hr

theorem publicBatchWrapper86_f3063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 3) = a (.wire 3 63) * a (.virt 611) := by
  have c11583 := (publicBatchWrapper86_copies361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11584 := (publicBatchWrapper86_copies362 a h).1
  have c11585 := (publicBatchWrapper86_copies362 a h).2.1
  have e_171_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_0
  simp only [← c11583, ← c11584, ← c11585] at e_171_0
  have hr := e_171_0
  linear_combination hr

theorem publicBatchWrapper86_f3064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 7) = a (.wire 3 63) * a (.virt 612) := by
  have c11586 := (publicBatchWrapper86_copies362 a h).2.2.1
  have c11587 := (publicBatchWrapper86_copies362 a h).2.2.2.1
  have c11588 := (publicBatchWrapper86_copies362 a h).2.2.2.2.1
  have e_171_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_1
  simp only [← c11586, ← c11587, ← c11588] at e_171_1
  have hr := e_171_1
  linear_combination hr

theorem publicBatchWrapper86_f3065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 11) = a (.wire 3 63) * a (.virt 613) := by
  have c11589 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.1
  have c11590 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.1
  have c11591 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.1
  have e_171_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_2
  simp only [← c11589, ← c11590, ← c11591] at e_171_2
  have hr := e_171_2
  linear_combination hr

theorem publicBatchWrapper86_f3066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 15) = a (.wire 3 63) * a (.virt 614) := by
  have c11592 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.1
  have c11593 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.1
  have c11594 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_171_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_3
  simp only [← c11592, ← c11593, ← c11594] at e_171_3
  have hr := e_171_3
  linear_combination hr

theorem publicBatchWrapper86_f3067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 19) = a (.wire 3 63) * a (.virt 616) := by
  have c11595 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11596 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11597 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_171_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_4
  simp only [← c11595, ← c11596, ← c11597] at e_171_4
  have hr := e_171_4
  linear_combination hr

theorem publicBatchWrapper86_f3068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 23) = a (.wire 3 63) * a (.virt 617) := by
  have c11598 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11599 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11600 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_171_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_5
  simp only [← c11598, ← c11599, ← c11600] at e_171_5
  have hr := e_171_5
  linear_combination hr

theorem publicBatchWrapper86_f3069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 27) = a (.wire 3 63) * a (.virt 618) := by
  have c11601 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11602 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11603 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_171_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_6
  simp only [← c11601, ← c11602, ← c11603] at e_171_6
  have hr := e_171_6
  linear_combination hr

theorem publicBatchWrapper86_f3070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 31) = a (.wire 3 63) * a (.virt 619) := by
  have c11604 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11605 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11606 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_171_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_7
  simp only [← c11604, ← c11605, ← c11606] at e_171_7
  have hr := e_171_7
  linear_combination hr

theorem publicBatchWrapper86_f3071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 35) = a (.wire 3 63) * a (.virt 621) := by
  have c11607 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11608 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11609 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_171_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_8
  simp only [← c11607, ← c11608, ← c11609] at e_171_8
  have hr := e_171_8
  linear_combination hr

theorem publicBatchWrapper86_f3072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 39) = a (.wire 3 63) * a (.virt 622) := by
  have c11610 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11611 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11612 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_171_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_9
  simp only [← c11610, ← c11611, ← c11612] at e_171_9
  have hr := e_171_9
  linear_combination hr

theorem publicBatchWrapper86_f3073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 43) = a (.wire 3 63) * a (.virt 623) := by
  have c11613 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11614 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11615 := (publicBatchWrapper86_copies362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_171_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_10
  simp only [← c11613, ← c11614, ← c11615] at e_171_10
  have hr := e_171_10
  linear_combination hr

theorem publicBatchWrapper86_f3074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 47) = a (.wire 3 63) * a (.virt 624) := by
  have c11616 := (publicBatchWrapper86_copies363 a h).1
  have c11617 := (publicBatchWrapper86_copies363 a h).2.1
  have c11618 := (publicBatchWrapper86_copies363 a h).2.2.1
  have e_171_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_11
  simp only [← c11616, ← c11617, ← c11618] at e_171_11
  have hr := e_171_11
  linear_combination hr

theorem publicBatchWrapper86_f3075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 51) = a (.wire 3 63) * a (.virt 626) := by
  have c11619 := (publicBatchWrapper86_copies363 a h).2.2.2.1
  have c11620 := (publicBatchWrapper86_copies363 a h).2.2.2.2.1
  have c11621 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.1
  have e_171_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_12
  simp only [← c11619, ← c11620, ← c11621] at e_171_12
  have hr := e_171_12
  linear_combination hr

theorem publicBatchWrapper86_f3076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 55) = a (.wire 3 63) * a (.virt 627) := by
  have c11622 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.1
  have c11623 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.1
  have c11624 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.1
  have e_171_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_13
  simp only [← c11622, ← c11623, ← c11624] at e_171_13
  have hr := e_171_13
  linear_combination hr

theorem publicBatchWrapper86_f3077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 59) = a (.wire 3 63) * a (.virt 628) := by
  have c11625 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.1
  have c11626 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11627 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_171_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_14
  simp only [← c11625, ← c11626, ← c11627] at e_171_14
  have hr := e_171_14
  linear_combination hr

theorem publicBatchWrapper86_f3078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 63) = a (.wire 3 63) * a (.virt 629) := by
  have c11628 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11629 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11630 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_171_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_15
  simp only [← c11628, ← c11629, ← c11630] at e_171_15
  have hr := e_171_15
  linear_combination hr

theorem publicBatchWrapper86_f3079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 67) = a (.wire 3 63) * a (.virt 631) := by
  have c11631 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11632 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11633 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_171_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_16
  simp only [← c11631, ← c11632, ← c11633] at e_171_16
  have hr := e_171_16
  linear_combination hr

theorem publicBatchWrapper86_f3080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 71) = a (.wire 3 63) * a (.virt 632) := by
  have c11634 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11635 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11636 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_171_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_17
  simp only [← c11634, ← c11635, ← c11636] at e_171_17
  have hr := e_171_17
  linear_combination hr

theorem publicBatchWrapper86_f3081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 75) = a (.wire 3 63) * a (.virt 633) := by
  have c11637 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11638 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11639 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_171_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_18
  simp only [← c11637, ← c11638, ← c11639] at e_171_18
  have hr := e_171_18
  linear_combination hr

theorem publicBatchWrapper86_f3082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 171 79) = a (.wire 3 63) * a (.virt 634) := by
  have c11640 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11641 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11642 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_171_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row171 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_171_19
  simp only [← c11640, ← c11641, ← c11642] at e_171_19
  have hr := e_171_19
  linear_combination hr

theorem publicBatchWrapper86_f3083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 3) = a (.wire 3 63) * a (.virt 636) := by
  have c11643 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11644 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11645 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_172_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_0
  simp only [← c11643, ← c11644, ← c11645] at e_172_0
  have hr := e_172_0
  linear_combination hr

theorem publicBatchWrapper86_f3084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 7) = a (.wire 3 63) * a (.virt 637) := by
  have c11646 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11647 := (publicBatchWrapper86_copies363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11648 := (publicBatchWrapper86_copies364 a h).1
  have e_172_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_1
  simp only [← c11646, ← c11647, ← c11648] at e_172_1
  have hr := e_172_1
  linear_combination hr

theorem publicBatchWrapper86_f3085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 11) = a (.wire 3 63) * a (.virt 638) := by
  have c11649 := (publicBatchWrapper86_copies364 a h).2.1
  have c11650 := (publicBatchWrapper86_copies364 a h).2.2.1
  have c11651 := (publicBatchWrapper86_copies364 a h).2.2.2.1
  have e_172_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_2
  simp only [← c11649, ← c11650, ← c11651] at e_172_2
  have hr := e_172_2
  linear_combination hr

theorem publicBatchWrapper86_f3086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 15) = a (.wire 3 63) * a (.virt 639) := by
  have c11652 := (publicBatchWrapper86_copies364 a h).2.2.2.2.1
  have c11653 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.1
  have c11654 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.1
  have e_172_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_3
  simp only [← c11652, ← c11653, ← c11654] at e_172_3
  have hr := e_172_3
  linear_combination hr

theorem publicBatchWrapper86_f3087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 19) = a (.wire 3 63) * a (.virt 641) := by
  have c11655 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.1
  have c11656 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.1
  have c11657 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.1
  have e_172_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_4
  simp only [← c11655, ← c11656, ← c11657] at e_172_4
  have hr := e_172_4
  linear_combination hr

theorem publicBatchWrapper86_f3088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 23) = a (.wire 3 63) * a (.virt 642) := by
  have c11658 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11659 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11660 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_172_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_5
  simp only [← c11658, ← c11659, ← c11660] at e_172_5
  have hr := e_172_5
  linear_combination hr

theorem publicBatchWrapper86_f3089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 27) = a (.wire 3 63) * a (.virt 643) := by
  have c11661 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11662 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11663 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_172_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_6
  simp only [← c11661, ← c11662, ← c11663] at e_172_6
  have hr := e_172_6
  linear_combination hr

theorem publicBatchWrapper86_f3090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 31) = a (.wire 3 63) * a (.virt 644) := by
  have c11664 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11665 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11666 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_172_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_7
  simp only [← c11664, ← c11665, ← c11666] at e_172_7
  have hr := e_172_7
  linear_combination hr

theorem publicBatchWrapper86_f3091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 35) = a (.wire 3 63) * a (.virt 646) := by
  have c11667 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11668 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11669 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_172_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_8
  simp only [← c11667, ← c11668, ← c11669] at e_172_8
  have hr := e_172_8
  linear_combination hr

theorem publicBatchWrapper86_f3092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 39) = a (.wire 3 63) * a (.virt 647) := by
  have c11670 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11671 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11672 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_172_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_9
  simp only [← c11670, ← c11671, ← c11672] at e_172_9
  have hr := e_172_9
  linear_combination hr

theorem publicBatchWrapper86_f3093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 43) = a (.wire 3 63) * a (.virt 648) := by
  have c11673 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11674 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11675 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_172_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_10
  simp only [← c11673, ← c11674, ← c11675] at e_172_10
  have hr := e_172_10
  linear_combination hr

theorem publicBatchWrapper86_f3094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 47) = a (.wire 3 63) * a (.virt 649) := by
  have c11676 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11677 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11678 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_172_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_11
  simp only [← c11676, ← c11677, ← c11678] at e_172_11
  have hr := e_172_11
  linear_combination hr

theorem publicBatchWrapper86_f3095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 51) = a (.wire 3 63) * a (.virt 651) := by
  have c11679 := (publicBatchWrapper86_copies364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11680 := (publicBatchWrapper86_copies365 a h).1
  have c11681 := (publicBatchWrapper86_copies365 a h).2.1
  have e_172_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_12
  simp only [← c11679, ← c11680, ← c11681] at e_172_12
  have hr := e_172_12
  linear_combination hr

theorem publicBatchWrapper86_f3096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 55) = a (.wire 3 63) * a (.virt 652) := by
  have c11682 := (publicBatchWrapper86_copies365 a h).2.2.1
  have c11683 := (publicBatchWrapper86_copies365 a h).2.2.2.1
  have c11684 := (publicBatchWrapper86_copies365 a h).2.2.2.2.1
  have e_172_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_13
  simp only [← c11682, ← c11683, ← c11684] at e_172_13
  have hr := e_172_13
  linear_combination hr

theorem publicBatchWrapper86_f3097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 59) = a (.wire 3 63) * a (.virt 653) := by
  have c11685 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.1
  have c11686 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.1
  have c11687 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.1
  have e_172_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_14
  simp only [← c11685, ← c11686, ← c11687] at e_172_14
  have hr := e_172_14
  linear_combination hr

theorem publicBatchWrapper86_f3098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 63) = a (.wire 3 63) * a (.virt 654) := by
  have c11688 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.1
  have c11689 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.1
  have c11690 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_172_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_15
  simp only [← c11688, ← c11689, ← c11690] at e_172_15
  have hr := e_172_15
  linear_combination hr

theorem publicBatchWrapper86_f3099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 67) = a (.wire 3 63) * a (.virt 656) := by
  have c11691 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11692 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11693 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_172_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_16
  simp only [← c11691, ← c11692, ← c11693] at e_172_16
  have hr := e_172_16
  linear_combination hr

theorem publicBatchWrapper86_f3100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 71) = a (.wire 3 63) * a (.virt 657) := by
  have c11694 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11695 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11696 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_172_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_17
  simp only [← c11694, ← c11695, ← c11696] at e_172_17
  have hr := e_172_17
  linear_combination hr

theorem publicBatchWrapper86_f3101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 75) = a (.wire 3 63) * a (.virt 658) := by
  have c11697 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11698 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11699 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_172_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_18
  simp only [← c11697, ← c11698, ← c11699] at e_172_18
  have hr := e_172_18
  linear_combination hr

theorem publicBatchWrapper86_f3102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 172 79) = a (.wire 3 63) * a (.virt 659) := by
  have c11700 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11701 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11702 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_172_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row172 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_172_19
  simp only [← c11700, ← c11701, ← c11702] at e_172_19
  have hr := e_172_19
  linear_combination hr

theorem publicBatchWrapper86_f3103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 3) = a (.wire 3 63) * a (.virt 661) := by
  have c11703 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11704 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11705 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_173_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_0
  simp only [← c11703, ← c11704, ← c11705] at e_173_0
  have hr := e_173_0
  linear_combination hr

theorem publicBatchWrapper86_f3104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 7) = a (.wire 3 63) * a (.virt 662) := by
  have c11706 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11707 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11708 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_173_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_1
  simp only [← c11706, ← c11707, ← c11708] at e_173_1
  have hr := e_173_1
  linear_combination hr

theorem publicBatchWrapper86_f3105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 11) = a (.wire 3 63) * a (.virt 663) := by
  have c11709 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11710 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11711 := (publicBatchWrapper86_copies365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_173_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_2
  simp only [← c11709, ← c11710, ← c11711] at e_173_2
  have hr := e_173_2
  linear_combination hr

theorem publicBatchWrapper86_f3106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 15) = a (.wire 3 63) * a (.virt 664) := by
  have c11712 := (publicBatchWrapper86_copies366 a h).1
  have c11713 := (publicBatchWrapper86_copies366 a h).2.1
  have c11714 := (publicBatchWrapper86_copies366 a h).2.2.1
  have e_173_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_3
  simp only [← c11712, ← c11713, ← c11714] at e_173_3
  have hr := e_173_3
  linear_combination hr

theorem publicBatchWrapper86_f3107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 19) = a (.wire 3 63) * a (.virt 666) := by
  have c11715 := (publicBatchWrapper86_copies366 a h).2.2.2.1
  have c11716 := (publicBatchWrapper86_copies366 a h).2.2.2.2.1
  have c11717 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.1
  have e_173_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_4
  simp only [← c11715, ← c11716, ← c11717] at e_173_4
  have hr := e_173_4
  linear_combination hr

theorem publicBatchWrapper86_f3108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 23) = a (.wire 3 63) * a (.virt 667) := by
  have c11718 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.1
  have c11719 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.1
  have c11720 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.1
  have e_173_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_5
  simp only [← c11718, ← c11719, ← c11720] at e_173_5
  have hr := e_173_5
  linear_combination hr

theorem publicBatchWrapper86_f3109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 27) = a (.wire 3 63) * a (.virt 668) := by
  have c11721 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.1
  have c11722 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11723 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_173_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_6
  simp only [← c11721, ← c11722, ← c11723] at e_173_6
  have hr := e_173_6
  linear_combination hr

theorem publicBatchWrapper86_f3110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 31) = a (.wire 3 63) * a (.virt 669) := by
  have c11724 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11725 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11726 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_173_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_7
  simp only [← c11724, ← c11725, ← c11726] at e_173_7
  have hr := e_173_7
  linear_combination hr

theorem publicBatchWrapper86_f3111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 35) = a (.wire 3 63) * a (.virt 671) := by
  have c11727 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11728 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11729 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_173_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_8
  simp only [← c11727, ← c11728, ← c11729] at e_173_8
  have hr := e_173_8
  linear_combination hr

theorem publicBatchWrapper86_f3112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 39) = a (.wire 3 63) * a (.virt 672) := by
  have c11730 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11731 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11732 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_173_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_9
  simp only [← c11730, ← c11731, ← c11732] at e_173_9
  have hr := e_173_9
  linear_combination hr

theorem publicBatchWrapper86_f3113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 43) = a (.wire 3 63) * a (.virt 673) := by
  have c11733 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11734 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11735 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_173_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_10
  simp only [← c11733, ← c11734, ← c11735] at e_173_10
  have hr := e_173_10
  linear_combination hr

theorem publicBatchWrapper86_f3114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 47) = a (.wire 3 63) * a (.virt 674) := by
  have c11736 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11737 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11738 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_173_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_11
  simp only [← c11736, ← c11737, ← c11738] at e_173_11
  have hr := e_173_11
  linear_combination hr

theorem publicBatchWrapper86_f3115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 51) = a (.wire 3 63) * a (.virt 676) := by
  have c11739 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11740 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11741 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_173_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_12
  simp only [← c11739, ← c11740, ← c11741] at e_173_12
  have hr := e_173_12
  linear_combination hr

theorem publicBatchWrapper86_f3116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 55) = a (.wire 3 63) * a (.virt 677) := by
  have c11742 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11743 := (publicBatchWrapper86_copies366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11744 := (publicBatchWrapper86_copies367 a h).1
  have e_173_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_13
  simp only [← c11742, ← c11743, ← c11744] at e_173_13
  have hr := e_173_13
  linear_combination hr

theorem publicBatchWrapper86_f3117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 59) = a (.wire 3 63) * a (.virt 678) := by
  have c11745 := (publicBatchWrapper86_copies367 a h).2.1
  have c11746 := (publicBatchWrapper86_copies367 a h).2.2.1
  have c11747 := (publicBatchWrapper86_copies367 a h).2.2.2.1
  have e_173_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_14
  simp only [← c11745, ← c11746, ← c11747] at e_173_14
  have hr := e_173_14
  linear_combination hr

theorem publicBatchWrapper86_f3118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 63) = a (.wire 3 63) * a (.virt 679) := by
  have c11748 := (publicBatchWrapper86_copies367 a h).2.2.2.2.1
  have c11749 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.1
  have c11750 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.1
  have e_173_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_15
  simp only [← c11748, ← c11749, ← c11750] at e_173_15
  have hr := e_173_15
  linear_combination hr

theorem publicBatchWrapper86_f3119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 67) = a (.wire 3 63) * a (.virt 681) := by
  have c11751 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.1
  have c11752 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.1
  have c11753 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.1
  have e_173_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_16
  simp only [← c11751, ← c11752, ← c11753] at e_173_16
  have hr := e_173_16
  linear_combination hr

theorem publicBatchWrapper86_f3120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 71) = a (.wire 3 63) * a (.virt 682) := by
  have c11754 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11755 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11756 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_173_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_17
  simp only [← c11754, ← c11755, ← c11756] at e_173_17
  have hr := e_173_17
  linear_combination hr

theorem publicBatchWrapper86_f3121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 75) = a (.wire 3 63) * a (.virt 683) := by
  have c11757 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11758 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11759 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_173_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_18
  simp only [← c11757, ← c11758, ← c11759] at e_173_18
  have hr := e_173_18
  linear_combination hr

theorem publicBatchWrapper86_f3122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 173 79) = a (.wire 3 63) * a (.virt 684) := by
  have c11760 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11761 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11762 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_173_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row173 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_173_19
  simp only [← c11760, ← c11761, ← c11762] at e_173_19
  have hr := e_173_19
  linear_combination hr

theorem publicBatchWrapper86_f3123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 3) = a (.wire 3 63) * a (.virt 686) := by
  have c11763 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11764 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11765 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_174_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_0
  simp only [← c11763, ← c11764, ← c11765] at e_174_0
  have hr := e_174_0
  linear_combination hr

theorem publicBatchWrapper86_f3124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 7) = a (.wire 3 63) * a (.virt 687) := by
  have c11766 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11767 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11768 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_174_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_1
  simp only [← c11766, ← c11767, ← c11768] at e_174_1
  have hr := e_174_1
  linear_combination hr

theorem publicBatchWrapper86_f3125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 11) = a (.wire 3 63) * a (.virt 688) := by
  have c11769 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11770 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11771 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_174_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_2
  simp only [← c11769, ← c11770, ← c11771] at e_174_2
  have hr := e_174_2
  linear_combination hr

theorem publicBatchWrapper86_f3126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 15) = a (.wire 3 63) * a (.virt 689) := by
  have c11772 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11773 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11774 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_174_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_3
  simp only [← c11772, ← c11773, ← c11774] at e_174_3
  have hr := e_174_3
  linear_combination hr

theorem publicBatchWrapper86_f3127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 19) = a (.wire 3 63) * a (.virt 691) := by
  have c11775 := (publicBatchWrapper86_copies367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11776 := (publicBatchWrapper86_copies368 a h).1
  have c11777 := (publicBatchWrapper86_copies368 a h).2.1
  have e_174_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_4
  simp only [← c11775, ← c11776, ← c11777] at e_174_4
  have hr := e_174_4
  linear_combination hr

theorem publicBatchWrapper86_f3128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 23) = a (.wire 3 63) * a (.virt 692) := by
  have c11778 := (publicBatchWrapper86_copies368 a h).2.2.1
  have c11779 := (publicBatchWrapper86_copies368 a h).2.2.2.1
  have c11780 := (publicBatchWrapper86_copies368 a h).2.2.2.2.1
  have e_174_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_5
  simp only [← c11778, ← c11779, ← c11780] at e_174_5
  have hr := e_174_5
  linear_combination hr

theorem publicBatchWrapper86_f3129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 27) = a (.wire 3 63) * a (.virt 693) := by
  have c11781 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.1
  have c11782 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.1
  have c11783 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.1
  have e_174_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_6
  simp only [← c11781, ← c11782, ← c11783] at e_174_6
  have hr := e_174_6
  linear_combination hr

theorem publicBatchWrapper86_f3130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 31) = a (.wire 3 63) * a (.virt 694) := by
  have c11784 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.1
  have c11785 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.1
  have c11786 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_174_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_7
  simp only [← c11784, ← c11785, ← c11786] at e_174_7
  have hr := e_174_7
  linear_combination hr

theorem publicBatchWrapper86_f3131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 35) = a (.wire 3 63) * a (.virt 696) := by
  have c11787 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11788 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11789 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_174_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_8
  simp only [← c11787, ← c11788, ← c11789] at e_174_8
  have hr := e_174_8
  linear_combination hr

theorem publicBatchWrapper86_f3132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 39) = a (.wire 3 63) * a (.virt 697) := by
  have c11790 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11791 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11792 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_174_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_9
  simp only [← c11790, ← c11791, ← c11792] at e_174_9
  have hr := e_174_9
  linear_combination hr

theorem publicBatchWrapper86_f3133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 43) = a (.wire 3 63) * a (.virt 698) := by
  have c11793 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11794 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11795 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_174_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_10
  simp only [← c11793, ← c11794, ← c11795] at e_174_10
  have hr := e_174_10
  linear_combination hr

theorem publicBatchWrapper86_f3134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 47) = a (.wire 3 63) * a (.virt 699) := by
  have c11796 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11797 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11798 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_174_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_11
  simp only [← c11796, ← c11797, ← c11798] at e_174_11
  have hr := e_174_11
  linear_combination hr

theorem publicBatchWrapper86_f3135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 51) = a (.wire 3 63) * a (.virt 701) := by
  have c11799 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11800 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11801 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_174_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_12
  simp only [← c11799, ← c11800, ← c11801] at e_174_12
  have hr := e_174_12
  linear_combination hr

theorem publicBatchWrapper86_f3136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 55) = a (.wire 3 63) * a (.virt 702) := by
  have c11802 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11803 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11804 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_174_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_13
  simp only [← c11802, ← c11803, ← c11804] at e_174_13
  have hr := e_174_13
  linear_combination hr

theorem publicBatchWrapper86_f3137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 59) = a (.wire 3 63) * a (.virt 703) := by
  have c11805 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11806 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11807 := (publicBatchWrapper86_copies368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_174_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_14
  simp only [← c11805, ← c11806, ← c11807] at e_174_14
  have hr := e_174_14
  linear_combination hr

theorem publicBatchWrapper86_f3138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 63) = a (.wire 3 63) * a (.virt 704) := by
  have c11808 := (publicBatchWrapper86_copies369 a h).1
  have c11809 := (publicBatchWrapper86_copies369 a h).2.1
  have c11810 := (publicBatchWrapper86_copies369 a h).2.2.1
  have e_174_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_15
  simp only [← c11808, ← c11809, ← c11810] at e_174_15
  have hr := e_174_15
  linear_combination hr

theorem publicBatchWrapper86_f3139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 67) = a (.wire 3 63) * a (.virt 706) := by
  have c11811 := (publicBatchWrapper86_copies369 a h).2.2.2.1
  have c11812 := (publicBatchWrapper86_copies369 a h).2.2.2.2.1
  have c11813 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.1
  have e_174_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_16
  simp only [← c11811, ← c11812, ← c11813] at e_174_16
  have hr := e_174_16
  linear_combination hr

theorem publicBatchWrapper86_f3140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 71) = a (.wire 3 63) * a (.virt 707) := by
  have c11814 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.1
  have c11815 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.1
  have c11816 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.1
  have e_174_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_17
  simp only [← c11814, ← c11815, ← c11816] at e_174_17
  have hr := e_174_17
  linear_combination hr

theorem publicBatchWrapper86_f3141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 75) = a (.wire 3 63) * a (.virt 708) := by
  have c11817 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.1
  have c11818 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11819 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_174_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_18
  simp only [← c11817, ← c11818, ← c11819] at e_174_18
  have hr := e_174_18
  linear_combination hr

theorem publicBatchWrapper86_f3142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 174 79) = a (.wire 3 63) * a (.virt 709) := by
  have c11820 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11821 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11822 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_174_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row174 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_174_19
  simp only [← c11820, ← c11821, ← c11822] at e_174_19
  have hr := e_174_19
  linear_combination hr

theorem publicBatchWrapper86_f3143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 3) = a (.wire 3 63) * a (.virt 711) := by
  have c11823 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11824 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11825 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_175_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_0
  simp only [← c11823, ← c11824, ← c11825] at e_175_0
  have hr := e_175_0
  linear_combination hr

theorem publicBatchWrapper86_f3144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 7) = a (.wire 3 63) * a (.virt 712) := by
  have c11826 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11827 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11828 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_175_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_1
  simp only [← c11826, ← c11827, ← c11828] at e_175_1
  have hr := e_175_1
  linear_combination hr

theorem publicBatchWrapper86_f3145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 11) = a (.wire 3 63) * a (.virt 713) := by
  have c11829 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11830 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11831 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_175_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_2
  simp only [← c11829, ← c11830, ← c11831] at e_175_2
  have hr := e_175_2
  linear_combination hr

theorem publicBatchWrapper86_f3146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 15) = a (.wire 3 63) * a (.virt 714) := by
  have c11832 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11833 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11834 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_175_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_3
  simp only [← c11832, ← c11833, ← c11834] at e_175_3
  have hr := e_175_3
  linear_combination hr

theorem publicBatchWrapper86_f3147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 19) = a (.wire 3 63) * a (.virt 716) := by
  have c11835 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11836 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11837 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_175_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_4
  simp only [← c11835, ← c11836, ← c11837] at e_175_4
  have hr := e_175_4
  linear_combination hr

theorem publicBatchWrapper86_f3148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 23) = a (.wire 3 63) * a (.virt 717) := by
  have c11838 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11839 := (publicBatchWrapper86_copies369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11840 := (publicBatchWrapper86_copies370 a h).1
  have e_175_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_5
  simp only [← c11838, ← c11839, ← c11840] at e_175_5
  have hr := e_175_5
  linear_combination hr

theorem publicBatchWrapper86_f3149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 27) = a (.wire 3 63) * a (.virt 718) := by
  have c11841 := (publicBatchWrapper86_copies370 a h).2.1
  have c11842 := (publicBatchWrapper86_copies370 a h).2.2.1
  have c11843 := (publicBatchWrapper86_copies370 a h).2.2.2.1
  have e_175_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_6
  simp only [← c11841, ← c11842, ← c11843] at e_175_6
  have hr := e_175_6
  linear_combination hr

theorem publicBatchWrapper86_f3150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 31) = a (.wire 3 63) * a (.virt 719) := by
  have c11844 := (publicBatchWrapper86_copies370 a h).2.2.2.2.1
  have c11845 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.1
  have c11846 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.1
  have e_175_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_7
  simp only [← c11844, ← c11845, ← c11846] at e_175_7
  have hr := e_175_7
  linear_combination hr

theorem publicBatchWrapper86_f3151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 35) = a (.wire 3 63) * a (.virt 721) := by
  have c11847 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.1
  have c11848 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.1
  have c11849 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.1
  have e_175_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_8
  simp only [← c11847, ← c11848, ← c11849] at e_175_8
  have hr := e_175_8
  linear_combination hr

theorem publicBatchWrapper86_f3152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 39) = a (.wire 3 63) * a (.virt 722) := by
  have c11850 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11851 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11852 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_175_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_9
  simp only [← c11850, ← c11851, ← c11852] at e_175_9
  have hr := e_175_9
  linear_combination hr

theorem publicBatchWrapper86_f3153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 43) = a (.wire 3 63) * a (.virt 723) := by
  have c11853 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11854 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11855 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_175_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_10
  simp only [← c11853, ← c11854, ← c11855] at e_175_10
  have hr := e_175_10
  linear_combination hr

theorem publicBatchWrapper86_f3154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 47) = a (.wire 3 63) * a (.virt 724) := by
  have c11856 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11857 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11858 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_175_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_11
  simp only [← c11856, ← c11857, ← c11858] at e_175_11
  have hr := e_175_11
  linear_combination hr

theorem publicBatchWrapper86_f3155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 51) = a (.wire 3 63) * a (.virt 726) := by
  have c11859 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11860 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11861 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_175_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_12
  simp only [← c11859, ← c11860, ← c11861] at e_175_12
  have hr := e_175_12
  linear_combination hr

theorem publicBatchWrapper86_f3156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 55) = a (.wire 3 63) * a (.virt 727) := by
  have c11862 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11863 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11864 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_175_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_13
  simp only [← c11862, ← c11863, ← c11864] at e_175_13
  have hr := e_175_13
  linear_combination hr

theorem publicBatchWrapper86_f3157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 59) = a (.wire 3 63) * a (.virt 728) := by
  have c11865 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11866 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11867 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_175_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_14
  simp only [← c11865, ← c11866, ← c11867] at e_175_14
  have hr := e_175_14
  linear_combination hr

theorem publicBatchWrapper86_f3158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 63) = a (.wire 3 63) * a (.virt 729) := by
  have c11868 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11869 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11870 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_175_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_15
  simp only [← c11868, ← c11869, ← c11870] at e_175_15
  have hr := e_175_15
  linear_combination hr

theorem publicBatchWrapper86_f3159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 67) = a (.wire 3 63) * a (.virt 731) := by
  have c11871 := (publicBatchWrapper86_copies370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11872 := (publicBatchWrapper86_copies371 a h).1
  have c11873 := (publicBatchWrapper86_copies371 a h).2.1
  have e_175_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_16
  simp only [← c11871, ← c11872, ← c11873] at e_175_16
  have hr := e_175_16
  linear_combination hr

theorem publicBatchWrapper86_f3160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 71) = a (.wire 3 63) * a (.virt 732) := by
  have c11874 := (publicBatchWrapper86_copies371 a h).2.2.1
  have c11875 := (publicBatchWrapper86_copies371 a h).2.2.2.1
  have c11876 := (publicBatchWrapper86_copies371 a h).2.2.2.2.1
  have e_175_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_17
  simp only [← c11874, ← c11875, ← c11876] at e_175_17
  have hr := e_175_17
  linear_combination hr

theorem publicBatchWrapper86_f3161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 75) = a (.wire 3 63) * a (.virt 733) := by
  have c11877 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.1
  have c11878 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.1
  have c11879 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.1
  have e_175_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_18
  simp only [← c11877, ← c11878, ← c11879] at e_175_18
  have hr := e_175_18
  linear_combination hr

theorem publicBatchWrapper86_f3162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 175 79) = a (.wire 3 63) * a (.virt 734) := by
  have c11880 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.1
  have c11881 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.1
  have c11882 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_175_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row175 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_175_19
  simp only [← c11880, ← c11881, ← c11882] at e_175_19
  have hr := e_175_19
  linear_combination hr

theorem publicBatchWrapper86_f3163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 3) = a (.wire 3 63) * a (.virt 736) := by
  have c11883 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11884 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11885 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_176_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_0
  simp only [← c11883, ← c11884, ← c11885] at e_176_0
  have hr := e_176_0
  linear_combination hr

theorem publicBatchWrapper86_f3164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 7) = a (.wire 3 63) * a (.virt 737) := by
  have c11886 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11887 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11888 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_176_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_1
  simp only [← c11886, ← c11887, ← c11888] at e_176_1
  have hr := e_176_1
  linear_combination hr

theorem publicBatchWrapper86_f3165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 11) = a (.wire 3 63) * a (.virt 738) := by
  have c11889 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11890 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11891 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_176_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_2
  simp only [← c11889, ← c11890, ← c11891] at e_176_2
  have hr := e_176_2
  linear_combination hr

theorem publicBatchWrapper86_f3166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 15) = a (.wire 3 63) * a (.virt 739) := by
  have c11892 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11893 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11894 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_176_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_3
  simp only [← c11892, ← c11893, ← c11894] at e_176_3
  have hr := e_176_3
  linear_combination hr

theorem publicBatchWrapper86_f3167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 19) = a (.wire 3 63) * a (.virt 741) := by
  have c11895 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11896 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11897 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_176_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_4
  simp only [← c11895, ← c11896, ← c11897] at e_176_4
  have hr := e_176_4
  linear_combination hr

theorem publicBatchWrapper86_f3168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 23) = a (.wire 3 63) * a (.virt 742) := by
  have c11898 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11899 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11900 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_176_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_5
  simp only [← c11898, ← c11899, ← c11900] at e_176_5
  have hr := e_176_5
  linear_combination hr

theorem publicBatchWrapper86_f3169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 27) = a (.wire 3 63) * a (.virt 743) := by
  have c11901 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11902 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11903 := (publicBatchWrapper86_copies371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_176_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_6
  simp only [← c11901, ← c11902, ← c11903] at e_176_6
  have hr := e_176_6
  linear_combination hr

theorem publicBatchWrapper86_f3170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 31) = a (.wire 3 63) * a (.virt 744) := by
  have c11904 := (publicBatchWrapper86_copies372 a h).1
  have c11905 := (publicBatchWrapper86_copies372 a h).2.1
  have c11906 := (publicBatchWrapper86_copies372 a h).2.2.1
  have e_176_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_7
  simp only [← c11904, ← c11905, ← c11906] at e_176_7
  have hr := e_176_7
  linear_combination hr

theorem publicBatchWrapper86_f3171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 35) = a (.wire 3 63) * a (.virt 746) := by
  have c11907 := (publicBatchWrapper86_copies372 a h).2.2.2.1
  have c11908 := (publicBatchWrapper86_copies372 a h).2.2.2.2.1
  have c11909 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.1
  have e_176_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_8
  simp only [← c11907, ← c11908, ← c11909] at e_176_8
  have hr := e_176_8
  linear_combination hr

theorem publicBatchWrapper86_f3172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 39) = a (.wire 3 63) * a (.virt 747) := by
  have c11910 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.1
  have c11911 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.1
  have c11912 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.1
  have e_176_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_9
  simp only [← c11910, ← c11911, ← c11912] at e_176_9
  have hr := e_176_9
  linear_combination hr

theorem publicBatchWrapper86_f3173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 43) = a (.wire 3 63) * a (.virt 748) := by
  have c11913 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.1
  have c11914 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11915 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_176_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_10
  simp only [← c11913, ← c11914, ← c11915] at e_176_10
  have hr := e_176_10
  linear_combination hr

theorem publicBatchWrapper86_f3174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 47) = a (.wire 3 63) * a (.virt 749) := by
  have c11916 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11917 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11918 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_176_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_11
  simp only [← c11916, ← c11917, ← c11918] at e_176_11
  have hr := e_176_11
  linear_combination hr

theorem publicBatchWrapper86_f3175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 51) = a (.wire 3 63) * a (.virt 751) := by
  have c11919 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11920 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11921 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_176_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_12
  simp only [← c11919, ← c11920, ← c11921] at e_176_12
  have hr := e_176_12
  linear_combination hr

theorem publicBatchWrapper86_f3176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 55) = a (.wire 3 63) * a (.virt 752) := by
  have c11922 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11923 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11924 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_176_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_13
  simp only [← c11922, ← c11923, ← c11924] at e_176_13
  have hr := e_176_13
  linear_combination hr

theorem publicBatchWrapper86_f3177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 59) = a (.wire 3 63) * a (.virt 753) := by
  have c11925 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11926 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11927 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_176_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_14
  simp only [← c11925, ← c11926, ← c11927] at e_176_14
  have hr := e_176_14
  linear_combination hr

theorem publicBatchWrapper86_f3178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 63) = a (.wire 3 63) * a (.virt 754) := by
  have c11928 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11929 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11930 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_176_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_15
  simp only [← c11928, ← c11929, ← c11930] at e_176_15
  have hr := e_176_15
  linear_combination hr

theorem publicBatchWrapper86_f3179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 67) = a (.wire 3 63) * a (.virt 756) := by
  have c11931 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11932 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11933 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_176_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_16
  simp only [← c11931, ← c11932, ← c11933] at e_176_16
  have hr := e_176_16
  linear_combination hr

theorem publicBatchWrapper86_f3180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 71) = a (.wire 3 63) * a (.virt 757) := by
  have c11934 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11935 := (publicBatchWrapper86_copies372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11936 := (publicBatchWrapper86_copies373 a h).1
  have e_176_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_17
  simp only [← c11934, ← c11935, ← c11936] at e_176_17
  have hr := e_176_17
  linear_combination hr

theorem publicBatchWrapper86_f3181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 75) = a (.wire 3 63) * a (.virt 758) := by
  have c11937 := (publicBatchWrapper86_copies373 a h).2.1
  have c11938 := (publicBatchWrapper86_copies373 a h).2.2.1
  have c11939 := (publicBatchWrapper86_copies373 a h).2.2.2.1
  have e_176_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_18
  simp only [← c11937, ← c11938, ← c11939] at e_176_18
  have hr := e_176_18
  linear_combination hr

theorem publicBatchWrapper86_f3182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 176 79) = a (.wire 3 63) * a (.virt 759) := by
  have c11940 := (publicBatchWrapper86_copies373 a h).2.2.2.2.1
  have c11941 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.1
  have c11942 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.1
  have e_176_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row176 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_176_19
  simp only [← c11940, ← c11941, ← c11942] at e_176_19
  have hr := e_176_19
  linear_combination hr

theorem publicBatchWrapper86_f3183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 3) = a (.wire 3 63) * a (.virt 761) := by
  have c11943 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.1
  have c11944 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.1
  have c11945 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.1
  have e_177_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_0
  simp only [← c11943, ← c11944, ← c11945] at e_177_0
  have hr := e_177_0
  linear_combination hr

theorem publicBatchWrapper86_f3184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 7) = a (.wire 3 63) * a (.virt 762) := by
  have c11946 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11947 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11948 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_177_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_1
  simp only [← c11946, ← c11947, ← c11948] at e_177_1
  have hr := e_177_1
  linear_combination hr

theorem publicBatchWrapper86_f3185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 11) = a (.wire 3 63) * a (.virt 763) := by
  have c11949 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11950 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11951 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_177_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_2
  simp only [← c11949, ← c11950, ← c11951] at e_177_2
  have hr := e_177_2
  linear_combination hr

theorem publicBatchWrapper86_f3186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 15) = a (.wire 3 63) * a (.virt 764) := by
  have c11952 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11953 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11954 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_177_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_3
  simp only [← c11952, ← c11953, ← c11954] at e_177_3
  have hr := e_177_3
  linear_combination hr

theorem publicBatchWrapper86_f3187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 19) = a (.wire 3 63) * a (.virt 766) := by
  have c11955 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11956 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11957 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_177_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_4
  simp only [← c11955, ← c11956, ← c11957] at e_177_4
  have hr := e_177_4
  linear_combination hr

theorem publicBatchWrapper86_f3188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 23) = a (.wire 3 63) * a (.virt 767) := by
  have c11958 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11959 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11960 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_177_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_5
  simp only [← c11958, ← c11959, ← c11960] at e_177_5
  have hr := e_177_5
  linear_combination hr

theorem publicBatchWrapper86_f3189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 27) = a (.wire 3 63) * a (.virt 768) := by
  have c11961 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11962 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11963 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_177_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_6
  simp only [← c11961, ← c11962, ← c11963] at e_177_6
  have hr := e_177_6
  linear_combination hr

theorem publicBatchWrapper86_f3190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 31) = a (.wire 3 63) * a (.virt 769) := by
  have c11964 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11965 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11966 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_177_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_7
  simp only [← c11964, ← c11965, ← c11966] at e_177_7
  have hr := e_177_7
  linear_combination hr

theorem publicBatchWrapper86_f3191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 35) = a (.wire 6 19) * a (.virt 811) := by
  have c11967 := (publicBatchWrapper86_copies373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c11968 := (publicBatchWrapper86_copies374 a h).1
  have c11969 := (publicBatchWrapper86_copies374 a h).2.1
  have e_177_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_8
  simp only [← c11967, ← c11968, ← c11969] at e_177_8
  have hr := e_177_8
  linear_combination hr

theorem publicBatchWrapper86_f3192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 39) = a (.wire 6 19) * a (.virt 812) := by
  have c11970 := (publicBatchWrapper86_copies374 a h).2.2.1
  have c11971 := (publicBatchWrapper86_copies374 a h).2.2.2.1
  have c11972 := (publicBatchWrapper86_copies374 a h).2.2.2.2.1
  have e_177_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_9
  simp only [← c11970, ← c11971, ← c11972] at e_177_9
  have hr := e_177_9
  linear_combination hr

theorem publicBatchWrapper86_f3193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 43) = a (.wire 6 19) * a (.virt 813) := by
  have c11973 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.1
  have c11974 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.1
  have c11975 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.1
  have e_177_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_10
  simp only [← c11973, ← c11974, ← c11975] at e_177_10
  have hr := e_177_10
  linear_combination hr

theorem publicBatchWrapper86_f3194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 47) = a (.wire 6 19) * a (.virt 814) := by
  have c11976 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.1
  have c11977 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.1
  have c11978 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_177_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_11
  simp only [← c11976, ← c11977, ← c11978] at e_177_11
  have hr := e_177_11
  linear_combination hr

theorem publicBatchWrapper86_f3195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 51) = a (.wire 6 19) * a (.virt 816) := by
  have c11979 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c11980 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11981 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_177_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_12
  simp only [← c11979, ← c11980, ← c11981] at e_177_12
  have hr := e_177_12
  linear_combination hr

theorem publicBatchWrapper86_f3196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 55) = a (.wire 6 19) * a (.virt 817) := by
  have c11982 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11983 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11984 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_177_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_13
  simp only [← c11982, ← c11983, ← c11984] at e_177_13
  have hr := e_177_13
  linear_combination hr

theorem publicBatchWrapper86_f3197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 59) = a (.wire 6 19) * a (.virt 818) := by
  have c11985 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11986 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11987 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_177_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_14
  simp only [← c11985, ← c11986, ← c11987] at e_177_14
  have hr := e_177_14
  linear_combination hr

theorem publicBatchWrapper86_f3198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 63) = a (.wire 6 19) * a (.virt 819) := by
  have c11988 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11989 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11990 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_177_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_15
  simp only [← c11988, ← c11989, ← c11990] at e_177_15
  have hr := e_177_15
  linear_combination hr

theorem publicBatchWrapper86_f3199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 67) = a (.wire 6 19) * a (.virt 821) := by
  have c11991 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11992 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11993 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_177_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_16
  simp only [← c11991, ← c11992, ← c11993] at e_177_16
  have hr := e_177_16
  linear_combination hr

theorem publicBatchWrapper86_f3200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 71) = a (.wire 6 19) * a (.virt 822) := by
  have c11994 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11995 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11996 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_177_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_17
  simp only [← c11994, ← c11995, ← c11996] at e_177_17
  have hr := e_177_17
  linear_combination hr

theorem publicBatchWrapper86_f3201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 75) = a (.wire 6 19) * a (.virt 823) := by
  have c11997 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11998 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c11999 := (publicBatchWrapper86_copies374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_177_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_18
  simp only [← c11997, ← c11998, ← c11999] at e_177_18
  have hr := e_177_18
  linear_combination hr

theorem publicBatchWrapper86_f3202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 177 79) = a (.wire 6 19) * a (.virt 824) := by
  have c12000 := (publicBatchWrapper86_copies375 a h).1
  have c12001 := (publicBatchWrapper86_copies375 a h).2.1
  have c12002 := (publicBatchWrapper86_copies375 a h).2.2.1
  have e_177_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row177 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_177_19
  simp only [← c12000, ← c12001, ← c12002] at e_177_19
  have hr := e_177_19
  linear_combination hr

theorem publicBatchWrapper86_f3203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 3) = a (.wire 6 19) * a (.virt 826) := by
  have c12003 := (publicBatchWrapper86_copies375 a h).2.2.2.1
  have c12004 := (publicBatchWrapper86_copies375 a h).2.2.2.2.1
  have c12005 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.1
  have e_178_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_0
  simp only [← c12003, ← c12004, ← c12005] at e_178_0
  have hr := e_178_0
  linear_combination hr

theorem publicBatchWrapper86_f3204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 7) = a (.wire 6 19) * a (.virt 827) := by
  have c12006 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.1
  have c12007 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.1
  have c12008 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.1
  have e_178_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_1
  simp only [← c12006, ← c12007, ← c12008] at e_178_1
  have hr := e_178_1
  linear_combination hr

theorem publicBatchWrapper86_f3205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 11) = a (.wire 6 19) * a (.virt 828) := by
  have c12009 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.1
  have c12010 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12011 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_178_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_2
  simp only [← c12009, ← c12010, ← c12011] at e_178_2
  have hr := e_178_2
  linear_combination hr

theorem publicBatchWrapper86_f3206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 15) = a (.wire 6 19) * a (.virt 829) := by
  have c12012 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12013 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12014 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_178_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_3
  simp only [← c12012, ← c12013, ← c12014] at e_178_3
  have hr := e_178_3
  linear_combination hr

theorem publicBatchWrapper86_f3207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 19) = a (.wire 6 19) * a (.virt 831) := by
  have c12015 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12016 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12017 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_178_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_4
  simp only [← c12015, ← c12016, ← c12017] at e_178_4
  have hr := e_178_4
  linear_combination hr

theorem publicBatchWrapper86_f3208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 23) = a (.wire 6 19) * a (.virt 832) := by
  have c12018 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12019 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12020 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_178_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_5
  simp only [← c12018, ← c12019, ← c12020] at e_178_5
  have hr := e_178_5
  linear_combination hr

theorem publicBatchWrapper86_f3209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 27) = a (.wire 6 19) * a (.virt 833) := by
  have c12021 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12022 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12023 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_178_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_6
  simp only [← c12021, ← c12022, ← c12023] at e_178_6
  have hr := e_178_6
  linear_combination hr

theorem publicBatchWrapper86_f3210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 31) = a (.wire 6 19) * a (.virt 834) := by
  have c12024 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12025 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12026 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_178_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_7
  simp only [← c12024, ← c12025, ← c12026] at e_178_7
  have hr := e_178_7
  linear_combination hr

theorem publicBatchWrapper86_f3211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 35) = a (.wire 6 19) * a (.virt 836) := by
  have c12027 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12028 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12029 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_178_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_8
  simp only [← c12027, ← c12028, ← c12029] at e_178_8
  have hr := e_178_8
  linear_combination hr

theorem publicBatchWrapper86_f3212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 39) = a (.wire 6 19) * a (.virt 837) := by
  have c12030 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12031 := (publicBatchWrapper86_copies375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12032 := (publicBatchWrapper86_copies376 a h).1
  have e_178_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_9
  simp only [← c12030, ← c12031, ← c12032] at e_178_9
  have hr := e_178_9
  linear_combination hr

theorem publicBatchWrapper86_f3213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 43) = a (.wire 6 19) * a (.virt 838) := by
  have c12033 := (publicBatchWrapper86_copies376 a h).2.1
  have c12034 := (publicBatchWrapper86_copies376 a h).2.2.1
  have c12035 := (publicBatchWrapper86_copies376 a h).2.2.2.1
  have e_178_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_10
  simp only [← c12033, ← c12034, ← c12035] at e_178_10
  have hr := e_178_10
  linear_combination hr

theorem publicBatchWrapper86_f3214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 47) = a (.wire 6 19) * a (.virt 839) := by
  have c12036 := (publicBatchWrapper86_copies376 a h).2.2.2.2.1
  have c12037 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.1
  have c12038 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.1
  have e_178_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_11
  simp only [← c12036, ← c12037, ← c12038] at e_178_11
  have hr := e_178_11
  linear_combination hr

theorem publicBatchWrapper86_f3215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 51) = a (.wire 6 19) * a (.virt 841) := by
  have c12039 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.1
  have c12040 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.1
  have c12041 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.1
  have e_178_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_12
  simp only [← c12039, ← c12040, ← c12041] at e_178_12
  have hr := e_178_12
  linear_combination hr

theorem publicBatchWrapper86_f3216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 55) = a (.wire 6 19) * a (.virt 842) := by
  have c12042 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12043 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12044 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_178_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_13
  simp only [← c12042, ← c12043, ← c12044] at e_178_13
  have hr := e_178_13
  linear_combination hr

theorem publicBatchWrapper86_f3217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 59) = a (.wire 6 19) * a (.virt 843) := by
  have c12045 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12046 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12047 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_178_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_14
  simp only [← c12045, ← c12046, ← c12047] at e_178_14
  have hr := e_178_14
  linear_combination hr

theorem publicBatchWrapper86_f3218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 63) = a (.wire 6 19) * a (.virt 844) := by
  have c12048 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12049 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12050 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_178_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_15
  simp only [← c12048, ← c12049, ← c12050] at e_178_15
  have hr := e_178_15
  linear_combination hr

theorem publicBatchWrapper86_f3219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 67) = a (.wire 6 19) * a (.virt 846) := by
  have c12051 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12052 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12053 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_178_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_16
  simp only [← c12051, ← c12052, ← c12053] at e_178_16
  have hr := e_178_16
  linear_combination hr

theorem publicBatchWrapper86_f3220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 71) = a (.wire 6 19) * a (.virt 847) := by
  have c12054 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12055 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12056 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_178_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_17
  simp only [← c12054, ← c12055, ← c12056] at e_178_17
  have hr := e_178_17
  linear_combination hr

theorem publicBatchWrapper86_f3221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 75) = a (.wire 6 19) * a (.virt 848) := by
  have c12057 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12058 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12059 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_178_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_18
  simp only [← c12057, ← c12058, ← c12059] at e_178_18
  have hr := e_178_18
  linear_combination hr

theorem publicBatchWrapper86_f3222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 178 79) = a (.wire 6 19) * a (.virt 849) := by
  have c12060 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12061 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12062 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_178_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row178 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_178_19
  simp only [← c12060, ← c12061, ← c12062] at e_178_19
  have hr := e_178_19
  linear_combination hr

theorem publicBatchWrapper86_f3223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 3) = a (.wire 6 19) * a (.virt 851) := by
  have c12063 := (publicBatchWrapper86_copies376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12064 := (publicBatchWrapper86_copies377 a h).1
  have c12065 := (publicBatchWrapper86_copies377 a h).2.1
  have e_179_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_0
  simp only [← c12063, ← c12064, ← c12065] at e_179_0
  have hr := e_179_0
  linear_combination hr

theorem publicBatchWrapper86_f3224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 7) = a (.wire 6 19) * a (.virt 852) := by
  have c12066 := (publicBatchWrapper86_copies377 a h).2.2.1
  have c12067 := (publicBatchWrapper86_copies377 a h).2.2.2.1
  have c12068 := (publicBatchWrapper86_copies377 a h).2.2.2.2.1
  have e_179_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_1
  simp only [← c12066, ← c12067, ← c12068] at e_179_1
  have hr := e_179_1
  linear_combination hr

theorem publicBatchWrapper86_f3225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 11) = a (.wire 6 19) * a (.virt 853) := by
  have c12069 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.1
  have c12070 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.1
  have c12071 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.1
  have e_179_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_2
  simp only [← c12069, ← c12070, ← c12071] at e_179_2
  have hr := e_179_2
  linear_combination hr

theorem publicBatchWrapper86_f3226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 15) = a (.wire 6 19) * a (.virt 854) := by
  have c12072 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.1
  have c12073 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.1
  have c12074 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_179_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_3
  simp only [← c12072, ← c12073, ← c12074] at e_179_3
  have hr := e_179_3
  linear_combination hr

theorem publicBatchWrapper86_f3227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 19) = a (.wire 6 19) * a (.virt 856) := by
  have c12075 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12076 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12077 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_179_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_4
  simp only [← c12075, ← c12076, ← c12077] at e_179_4
  have hr := e_179_4
  linear_combination hr

theorem publicBatchWrapper86_f3228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 23) = a (.wire 6 19) * a (.virt 857) := by
  have c12078 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12079 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12080 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_179_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_5
  simp only [← c12078, ← c12079, ← c12080] at e_179_5
  have hr := e_179_5
  linear_combination hr

theorem publicBatchWrapper86_f3229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 27) = a (.wire 6 19) * a (.virt 858) := by
  have c12081 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12082 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12083 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_179_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_6
  simp only [← c12081, ← c12082, ← c12083] at e_179_6
  have hr := e_179_6
  linear_combination hr

theorem publicBatchWrapper86_f3230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 31) = a (.wire 6 19) * a (.virt 859) := by
  have c12084 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12085 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12086 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_179_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_7
  simp only [← c12084, ← c12085, ← c12086] at e_179_7
  have hr := e_179_7
  linear_combination hr

theorem publicBatchWrapper86_f3231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 35) = a (.wire 6 19) * a (.virt 861) := by
  have c12087 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12088 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12089 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_179_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_8
  simp only [← c12087, ← c12088, ← c12089] at e_179_8
  have hr := e_179_8
  linear_combination hr

theorem publicBatchWrapper86_f3232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 39) = a (.wire 6 19) * a (.virt 862) := by
  have c12090 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12091 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12092 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_179_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_9
  simp only [← c12090, ← c12091, ← c12092] at e_179_9
  have hr := e_179_9
  linear_combination hr

theorem publicBatchWrapper86_f3233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 43) = a (.wire 6 19) * a (.virt 863) := by
  have c12093 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12094 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12095 := (publicBatchWrapper86_copies377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_179_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_10
  simp only [← c12093, ← c12094, ← c12095] at e_179_10
  have hr := e_179_10
  linear_combination hr

theorem publicBatchWrapper86_f3234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 47) = a (.wire 6 19) * a (.virt 864) := by
  have c12096 := (publicBatchWrapper86_copies378 a h).1
  have c12097 := (publicBatchWrapper86_copies378 a h).2.1
  have c12098 := (publicBatchWrapper86_copies378 a h).2.2.1
  have e_179_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_11
  simp only [← c12096, ← c12097, ← c12098] at e_179_11
  have hr := e_179_11
  linear_combination hr

theorem publicBatchWrapper86_f3235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 51) = a (.wire 6 19) * a (.virt 866) := by
  have c12099 := (publicBatchWrapper86_copies378 a h).2.2.2.1
  have c12100 := (publicBatchWrapper86_copies378 a h).2.2.2.2.1
  have c12101 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.1
  have e_179_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_12
  simp only [← c12099, ← c12100, ← c12101] at e_179_12
  have hr := e_179_12
  linear_combination hr

theorem publicBatchWrapper86_f3236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 55) = a (.wire 6 19) * a (.virt 867) := by
  have c12102 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.1
  have c12103 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.1
  have c12104 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.1
  have e_179_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_13
  simp only [← c12102, ← c12103, ← c12104] at e_179_13
  have hr := e_179_13
  linear_combination hr

theorem publicBatchWrapper86_f3237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 59) = a (.wire 6 19) * a (.virt 868) := by
  have c12105 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.1
  have c12106 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12107 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_179_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_14
  simp only [← c12105, ← c12106, ← c12107] at e_179_14
  have hr := e_179_14
  linear_combination hr

theorem publicBatchWrapper86_f3238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 63) = a (.wire 6 19) * a (.virt 869) := by
  have c12108 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12109 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12110 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_179_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_15
  simp only [← c12108, ← c12109, ← c12110] at e_179_15
  have hr := e_179_15
  linear_combination hr

theorem publicBatchWrapper86_f3239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 67) = a (.wire 6 19) * a (.virt 871) := by
  have c12111 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12112 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12113 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_179_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_16
  simp only [← c12111, ← c12112, ← c12113] at e_179_16
  have hr := e_179_16
  linear_combination hr

theorem publicBatchWrapper86_f3240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 71) = a (.wire 6 19) * a (.virt 872) := by
  have c12114 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12115 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12116 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_179_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_17
  simp only [← c12114, ← c12115, ← c12116] at e_179_17
  have hr := e_179_17
  linear_combination hr

theorem publicBatchWrapper86_f3241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 75) = a (.wire 6 19) * a (.virt 873) := by
  have c12117 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12118 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12119 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_179_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_18
  simp only [← c12117, ← c12118, ← c12119] at e_179_18
  have hr := e_179_18
  linear_combination hr

theorem publicBatchWrapper86_f3242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 179 79) = a (.wire 6 19) * a (.virt 874) := by
  have c12120 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12121 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12122 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_179_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row179 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_179_19
  simp only [← c12120, ← c12121, ← c12122] at e_179_19
  have hr := e_179_19
  linear_combination hr

theorem publicBatchWrapper86_f3243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 3) = a (.wire 6 19) * a (.virt 876) := by
  have c12123 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12124 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12125 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_180_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_0
  simp only [← c12123, ← c12124, ← c12125] at e_180_0
  have hr := e_180_0
  linear_combination hr

theorem publicBatchWrapper86_f3244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 7) = a (.wire 6 19) * a (.virt 877) := by
  have c12126 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12127 := (publicBatchWrapper86_copies378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12128 := (publicBatchWrapper86_copies379 a h).1
  have e_180_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_1
  simp only [← c12126, ← c12127, ← c12128] at e_180_1
  have hr := e_180_1
  linear_combination hr

theorem publicBatchWrapper86_f3245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 11) = a (.wire 6 19) * a (.virt 878) := by
  have c12129 := (publicBatchWrapper86_copies379 a h).2.1
  have c12130 := (publicBatchWrapper86_copies379 a h).2.2.1
  have c12131 := (publicBatchWrapper86_copies379 a h).2.2.2.1
  have e_180_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_2
  simp only [← c12129, ← c12130, ← c12131] at e_180_2
  have hr := e_180_2
  linear_combination hr

theorem publicBatchWrapper86_f3246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 15) = a (.wire 6 19) * a (.virt 879) := by
  have c12132 := (publicBatchWrapper86_copies379 a h).2.2.2.2.1
  have c12133 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.1
  have c12134 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.1
  have e_180_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_3
  simp only [← c12132, ← c12133, ← c12134] at e_180_3
  have hr := e_180_3
  linear_combination hr

theorem publicBatchWrapper86_f3247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 19) = a (.wire 6 19) * a (.virt 881) := by
  have c12135 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.1
  have c12136 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.1
  have c12137 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.1
  have e_180_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_4
  simp only [← c12135, ← c12136, ← c12137] at e_180_4
  have hr := e_180_4
  linear_combination hr

theorem publicBatchWrapper86_f3248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 23) = a (.wire 6 19) * a (.virt 882) := by
  have c12138 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12139 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12140 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_180_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_5
  simp only [← c12138, ← c12139, ← c12140] at e_180_5
  have hr := e_180_5
  linear_combination hr

theorem publicBatchWrapper86_f3249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 27) = a (.wire 6 19) * a (.virt 883) := by
  have c12141 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12142 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12143 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_180_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_6
  simp only [← c12141, ← c12142, ← c12143] at e_180_6
  have hr := e_180_6
  linear_combination hr

theorem publicBatchWrapper86_f3250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 31) = a (.wire 6 19) * a (.virt 884) := by
  have c12144 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12145 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12146 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_180_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_7
  simp only [← c12144, ← c12145, ← c12146] at e_180_7
  have hr := e_180_7
  linear_combination hr

theorem publicBatchWrapper86_f3251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 35) = a (.wire 6 19) * a (.virt 886) := by
  have c12147 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12148 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12149 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_180_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_8
  simp only [← c12147, ← c12148, ← c12149] at e_180_8
  have hr := e_180_8
  linear_combination hr

theorem publicBatchWrapper86_f3252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 39) = a (.wire 6 19) * a (.virt 887) := by
  have c12150 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12151 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12152 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_180_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_9
  simp only [← c12150, ← c12151, ← c12152] at e_180_9
  have hr := e_180_9
  linear_combination hr

theorem publicBatchWrapper86_f3253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 43) = a (.wire 6 19) * a (.virt 888) := by
  have c12153 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12154 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12155 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_180_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_10
  simp only [← c12153, ← c12154, ← c12155] at e_180_10
  have hr := e_180_10
  linear_combination hr

theorem publicBatchWrapper86_f3254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 47) = a (.wire 6 19) * a (.virt 889) := by
  have c12156 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12157 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12158 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_180_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_11
  simp only [← c12156, ← c12157, ← c12158] at e_180_11
  have hr := e_180_11
  linear_combination hr

theorem publicBatchWrapper86_f3255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 51) = a (.wire 6 19) * a (.virt 891) := by
  have c12159 := (publicBatchWrapper86_copies379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12160 := (publicBatchWrapper86_copies380 a h).1
  have c12161 := (publicBatchWrapper86_copies380 a h).2.1
  have e_180_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_12
  simp only [← c12159, ← c12160, ← c12161] at e_180_12
  have hr := e_180_12
  linear_combination hr

theorem publicBatchWrapper86_f3256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 55) = a (.wire 6 19) * a (.virt 892) := by
  have c12162 := (publicBatchWrapper86_copies380 a h).2.2.1
  have c12163 := (publicBatchWrapper86_copies380 a h).2.2.2.1
  have c12164 := (publicBatchWrapper86_copies380 a h).2.2.2.2.1
  have e_180_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_13
  simp only [← c12162, ← c12163, ← c12164] at e_180_13
  have hr := e_180_13
  linear_combination hr

theorem publicBatchWrapper86_f3257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 59) = a (.wire 6 19) * a (.virt 893) := by
  have c12165 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.1
  have c12166 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.1
  have c12167 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.1
  have e_180_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_14
  simp only [← c12165, ← c12166, ← c12167] at e_180_14
  have hr := e_180_14
  linear_combination hr

theorem publicBatchWrapper86_f3258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 63) = a (.wire 6 19) * a (.virt 894) := by
  have c12168 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.1
  have c12169 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.1
  have c12170 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_180_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_15
  simp only [← c12168, ← c12169, ← c12170] at e_180_15
  have hr := e_180_15
  linear_combination hr

theorem publicBatchWrapper86_f3259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 67) = a (.wire 6 19) * a (.virt 896) := by
  have c12171 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12172 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12173 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_180_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_16
  simp only [← c12171, ← c12172, ← c12173] at e_180_16
  have hr := e_180_16
  linear_combination hr

theorem publicBatchWrapper86_f3260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 71) = a (.wire 6 19) * a (.virt 897) := by
  have c12174 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12175 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12176 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_180_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_17
  simp only [← c12174, ← c12175, ← c12176] at e_180_17
  have hr := e_180_17
  linear_combination hr

theorem publicBatchWrapper86_f3261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 75) = a (.wire 6 19) * a (.virt 898) := by
  have c12177 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12178 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12179 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_180_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_18
  simp only [← c12177, ← c12178, ← c12179] at e_180_18
  have hr := e_180_18
  linear_combination hr

theorem publicBatchWrapper86_f3262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 180 79) = a (.wire 6 19) * a (.virt 899) := by
  have c12180 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12181 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12182 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_180_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row180 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_180_19
  simp only [← c12180, ← c12181, ← c12182] at e_180_19
  have hr := e_180_19
  linear_combination hr

theorem publicBatchWrapper86_f3263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 3) = a (.wire 6 19) * a (.virt 901) := by
  have c12183 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12184 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12185 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_181_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_0
  simp only [← c12183, ← c12184, ← c12185] at e_181_0
  have hr := e_181_0
  linear_combination hr

theorem publicBatchWrapper86_f3264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 7) = a (.wire 6 19) * a (.virt 902) := by
  have c12186 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12187 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12188 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_181_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_1
  simp only [← c12186, ← c12187, ← c12188] at e_181_1
  have hr := e_181_1
  linear_combination hr

theorem publicBatchWrapper86_f3265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 11) = a (.wire 6 19) * a (.virt 903) := by
  have c12189 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12190 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12191 := (publicBatchWrapper86_copies380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_181_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_2
  simp only [← c12189, ← c12190, ← c12191] at e_181_2
  have hr := e_181_2
  linear_combination hr

theorem publicBatchWrapper86_f3266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 15) = a (.wire 6 19) * a (.virt 904) := by
  have c12192 := (publicBatchWrapper86_copies381 a h).1
  have c12193 := (publicBatchWrapper86_copies381 a h).2.1
  have c12194 := (publicBatchWrapper86_copies381 a h).2.2.1
  have e_181_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_3
  simp only [← c12192, ← c12193, ← c12194] at e_181_3
  have hr := e_181_3
  linear_combination hr

theorem publicBatchWrapper86_f3267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 19) = a (.wire 6 19) * a (.virt 906) := by
  have c12195 := (publicBatchWrapper86_copies381 a h).2.2.2.1
  have c12196 := (publicBatchWrapper86_copies381 a h).2.2.2.2.1
  have c12197 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.1
  have e_181_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_4
  simp only [← c12195, ← c12196, ← c12197] at e_181_4
  have hr := e_181_4
  linear_combination hr

theorem publicBatchWrapper86_f3268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 23) = a (.wire 6 19) * a (.virt 907) := by
  have c12198 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.1
  have c12199 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.1
  have c12200 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.1
  have e_181_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_5
  simp only [← c12198, ← c12199, ← c12200] at e_181_5
  have hr := e_181_5
  linear_combination hr

theorem publicBatchWrapper86_f3269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 27) = a (.wire 6 19) * a (.virt 908) := by
  have c12201 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.1
  have c12202 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12203 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_181_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_6
  simp only [← c12201, ← c12202, ← c12203] at e_181_6
  have hr := e_181_6
  linear_combination hr

theorem publicBatchWrapper86_f3270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 31) = a (.wire 6 19) * a (.virt 909) := by
  have c12204 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12205 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12206 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_181_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_7
  simp only [← c12204, ← c12205, ← c12206] at e_181_7
  have hr := e_181_7
  linear_combination hr

theorem publicBatchWrapper86_f3271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 35) = a (.wire 6 19) * a (.virt 911) := by
  have c12207 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12208 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12209 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_181_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_8
  simp only [← c12207, ← c12208, ← c12209] at e_181_8
  have hr := e_181_8
  linear_combination hr

theorem publicBatchWrapper86_f3272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 39) = a (.wire 6 19) * a (.virt 912) := by
  have c12210 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12211 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12212 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_181_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_9
  simp only [← c12210, ← c12211, ← c12212] at e_181_9
  have hr := e_181_9
  linear_combination hr

theorem publicBatchWrapper86_f3273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 43) = a (.wire 6 19) * a (.virt 913) := by
  have c12213 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12214 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12215 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_181_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_10
  simp only [← c12213, ← c12214, ← c12215] at e_181_10
  have hr := e_181_10
  linear_combination hr

theorem publicBatchWrapper86_f3274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 47) = a (.wire 6 19) * a (.virt 914) := by
  have c12216 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12217 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12218 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_181_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_11
  simp only [← c12216, ← c12217, ← c12218] at e_181_11
  have hr := e_181_11
  linear_combination hr

theorem publicBatchWrapper86_f3275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 51) = a (.wire 6 19) * a (.virt 916) := by
  have c12219 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12220 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12221 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_181_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_12
  simp only [← c12219, ← c12220, ← c12221] at e_181_12
  have hr := e_181_12
  linear_combination hr

theorem publicBatchWrapper86_f3276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 55) = a (.wire 6 19) * a (.virt 917) := by
  have c12222 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12223 := (publicBatchWrapper86_copies381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12224 := (publicBatchWrapper86_copies382 a h).1
  have e_181_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_13
  simp only [← c12222, ← c12223, ← c12224] at e_181_13
  have hr := e_181_13
  linear_combination hr

theorem publicBatchWrapper86_f3277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 59) = a (.wire 6 19) * a (.virt 918) := by
  have c12225 := (publicBatchWrapper86_copies382 a h).2.1
  have c12226 := (publicBatchWrapper86_copies382 a h).2.2.1
  have c12227 := (publicBatchWrapper86_copies382 a h).2.2.2.1
  have e_181_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_14
  simp only [← c12225, ← c12226, ← c12227] at e_181_14
  have hr := e_181_14
  linear_combination hr

theorem publicBatchWrapper86_f3278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 63) = a (.wire 6 19) * a (.virt 919) := by
  have c12228 := (publicBatchWrapper86_copies382 a h).2.2.2.2.1
  have c12229 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.1
  have c12230 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.1
  have e_181_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_15
  simp only [← c12228, ← c12229, ← c12230] at e_181_15
  have hr := e_181_15
  linear_combination hr

theorem publicBatchWrapper86_f3279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 67) = a (.wire 6 19) * a (.virt 921) := by
  have c12231 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.1
  have c12232 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.1
  have c12233 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.1
  have e_181_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_16
  simp only [← c12231, ← c12232, ← c12233] at e_181_16
  have hr := e_181_16
  linear_combination hr

theorem publicBatchWrapper86_f3280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 71) = a (.wire 6 19) * a (.virt 922) := by
  have c12234 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12235 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12236 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_181_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_17
  simp only [← c12234, ← c12235, ← c12236] at e_181_17
  have hr := e_181_17
  linear_combination hr

theorem publicBatchWrapper86_f3281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 75) = a (.wire 6 19) * a (.virt 923) := by
  have c12237 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12238 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12239 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_181_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_18
  simp only [← c12237, ← c12238, ← c12239] at e_181_18
  have hr := e_181_18
  linear_combination hr

theorem publicBatchWrapper86_f3282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 181 79) = a (.wire 6 19) * a (.virt 924) := by
  have c12240 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12241 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12242 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_181_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row181 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_181_19
  simp only [← c12240, ← c12241, ← c12242] at e_181_19
  have hr := e_181_19
  linear_combination hr

theorem publicBatchWrapper86_f3283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 3) = a (.wire 6 19) * a (.virt 926) := by
  have c12243 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12244 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12245 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_182_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_0
  simp only [← c12243, ← c12244, ← c12245] at e_182_0
  have hr := e_182_0
  linear_combination hr

theorem publicBatchWrapper86_f3284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 7) = a (.wire 6 19) * a (.virt 927) := by
  have c12246 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12247 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12248 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_182_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_1
  simp only [← c12246, ← c12247, ← c12248] at e_182_1
  have hr := e_182_1
  linear_combination hr

theorem publicBatchWrapper86_f3285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 11) = a (.wire 6 19) * a (.virt 928) := by
  have c12249 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12250 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12251 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_182_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_2
  simp only [← c12249, ← c12250, ← c12251] at e_182_2
  have hr := e_182_2
  linear_combination hr

theorem publicBatchWrapper86_f3286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 15) = a (.wire 6 19) * a (.virt 929) := by
  have c12252 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12253 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12254 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_182_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_3
  simp only [← c12252, ← c12253, ← c12254] at e_182_3
  have hr := e_182_3
  linear_combination hr

theorem publicBatchWrapper86_f3287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 19) = a (.wire 6 19) * a (.virt 931) := by
  have c12255 := (publicBatchWrapper86_copies382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12256 := (publicBatchWrapper86_copies383 a h).1
  have c12257 := (publicBatchWrapper86_copies383 a h).2.1
  have e_182_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_4
  simp only [← c12255, ← c12256, ← c12257] at e_182_4
  have hr := e_182_4
  linear_combination hr

theorem publicBatchWrapper86_f3288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 23) = a (.wire 6 19) * a (.virt 932) := by
  have c12258 := (publicBatchWrapper86_copies383 a h).2.2.1
  have c12259 := (publicBatchWrapper86_copies383 a h).2.2.2.1
  have c12260 := (publicBatchWrapper86_copies383 a h).2.2.2.2.1
  have e_182_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_5
  simp only [← c12258, ← c12259, ← c12260] at e_182_5
  have hr := e_182_5
  linear_combination hr

theorem publicBatchWrapper86_f3289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 27) = a (.wire 6 19) * a (.virt 933) := by
  have c12261 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.1
  have c12262 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.1
  have c12263 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.1
  have e_182_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_6
  simp only [← c12261, ← c12262, ← c12263] at e_182_6
  have hr := e_182_6
  linear_combination hr

theorem publicBatchWrapper86_f3290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 31) = a (.wire 6 19) * a (.virt 934) := by
  have c12264 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.1
  have c12265 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.1
  have c12266 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_182_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_7
  simp only [← c12264, ← c12265, ← c12266] at e_182_7
  have hr := e_182_7
  linear_combination hr

theorem publicBatchWrapper86_f3291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 35) = a (.wire 6 19) * a (.virt 936) := by
  have c12267 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12268 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12269 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_182_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_8
  simp only [← c12267, ← c12268, ← c12269] at e_182_8
  have hr := e_182_8
  linear_combination hr

theorem publicBatchWrapper86_f3292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 39) = a (.wire 6 19) * a (.virt 937) := by
  have c12270 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12271 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12272 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_182_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_9
  simp only [← c12270, ← c12271, ← c12272] at e_182_9
  have hr := e_182_9
  linear_combination hr

theorem publicBatchWrapper86_f3293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 43) = a (.wire 6 19) * a (.virt 938) := by
  have c12273 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12274 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12275 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_182_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_10
  simp only [← c12273, ← c12274, ← c12275] at e_182_10
  have hr := e_182_10
  linear_combination hr

theorem publicBatchWrapper86_f3294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 47) = a (.wire 6 19) * a (.virt 939) := by
  have c12276 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12277 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12278 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_182_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_11
  simp only [← c12276, ← c12277, ← c12278] at e_182_11
  have hr := e_182_11
  linear_combination hr

theorem publicBatchWrapper86_f3295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 51) = a (.wire 6 19) * a (.virt 941) := by
  have c12279 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12280 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12281 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_182_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_12
  simp only [← c12279, ← c12280, ← c12281] at e_182_12
  have hr := e_182_12
  linear_combination hr

theorem publicBatchWrapper86_f3296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 55) = a (.wire 6 19) * a (.virt 942) := by
  have c12282 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12283 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12284 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_182_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_13
  simp only [← c12282, ← c12283, ← c12284] at e_182_13
  have hr := e_182_13
  linear_combination hr

theorem publicBatchWrapper86_f3297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 59) = a (.wire 6 19) * a (.virt 943) := by
  have c12285 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12286 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12287 := (publicBatchWrapper86_copies383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_182_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_14
  simp only [← c12285, ← c12286, ← c12287] at e_182_14
  have hr := e_182_14
  linear_combination hr

theorem publicBatchWrapper86_f3298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 63) = a (.wire 6 19) * a (.virt 944) := by
  have c12288 := (publicBatchWrapper86_copies384 a h).1
  have c12289 := (publicBatchWrapper86_copies384 a h).2.1
  have c12290 := (publicBatchWrapper86_copies384 a h).2.2.1
  have e_182_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_15
  simp only [← c12288, ← c12289, ← c12290] at e_182_15
  have hr := e_182_15
  linear_combination hr

theorem publicBatchWrapper86_f3299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 67) = a (.wire 6 19) * a (.virt 946) := by
  have c12291 := (publicBatchWrapper86_copies384 a h).2.2.2.1
  have c12292 := (publicBatchWrapper86_copies384 a h).2.2.2.2.1
  have c12293 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.1
  have e_182_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_16
  simp only [← c12291, ← c12292, ← c12293] at e_182_16
  have hr := e_182_16
  linear_combination hr

theorem publicBatchWrapper86_f3300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 71) = a (.wire 6 19) * a (.virt 947) := by
  have c12294 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.1
  have c12295 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.1
  have c12296 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.1
  have e_182_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_17
  simp only [← c12294, ← c12295, ← c12296] at e_182_17
  have hr := e_182_17
  linear_combination hr

theorem publicBatchWrapper86_f3301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 75) = a (.wire 6 19) * a (.virt 948) := by
  have c12297 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.1
  have c12298 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12299 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_182_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_18
  simp only [← c12297, ← c12298, ← c12299] at e_182_18
  have hr := e_182_18
  linear_combination hr

theorem publicBatchWrapper86_f3302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 182 79) = a (.wire 6 19) * a (.virt 949) := by
  have c12300 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12301 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12302 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_182_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row182 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_182_19
  simp only [← c12300, ← c12301, ← c12302] at e_182_19
  have hr := e_182_19
  linear_combination hr

theorem publicBatchWrapper86_f3303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 3) = a (.wire 6 19) * a (.virt 951) := by
  have c12303 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12304 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12305 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_183_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_0
  simp only [← c12303, ← c12304, ← c12305] at e_183_0
  have hr := e_183_0
  linear_combination hr

theorem publicBatchWrapper86_f3304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 7) = a (.wire 6 19) * a (.virt 952) := by
  have c12306 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12307 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12308 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_183_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_1
  simp only [← c12306, ← c12307, ← c12308] at e_183_1
  have hr := e_183_1
  linear_combination hr

theorem publicBatchWrapper86_f3305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 11) = a (.wire 6 19) * a (.virt 953) := by
  have c12309 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12310 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12311 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_183_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_2
  simp only [← c12309, ← c12310, ← c12311] at e_183_2
  have hr := e_183_2
  linear_combination hr

theorem publicBatchWrapper86_f3306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 15) = a (.wire 6 19) * a (.virt 954) := by
  have c12312 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12313 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12314 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_183_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_3
  simp only [← c12312, ← c12313, ← c12314] at e_183_3
  have hr := e_183_3
  linear_combination hr

theorem publicBatchWrapper86_f3307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 19) = a (.wire 6 19) * a (.virt 956) := by
  have c12315 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12316 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12317 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_183_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_4
  simp only [← c12315, ← c12316, ← c12317] at e_183_4
  have hr := e_183_4
  linear_combination hr

theorem publicBatchWrapper86_f3308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 23) = a (.wire 6 19) * a (.virt 957) := by
  have c12318 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12319 := (publicBatchWrapper86_copies384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12320 := (publicBatchWrapper86_copies385 a h).1
  have e_183_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_5
  simp only [← c12318, ← c12319, ← c12320] at e_183_5
  have hr := e_183_5
  linear_combination hr

theorem publicBatchWrapper86_f3309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 27) = a (.wire 6 19) * a (.virt 958) := by
  have c12321 := (publicBatchWrapper86_copies385 a h).2.1
  have c12322 := (publicBatchWrapper86_copies385 a h).2.2.1
  have c12323 := (publicBatchWrapper86_copies385 a h).2.2.2.1
  have e_183_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_6
  simp only [← c12321, ← c12322, ← c12323] at e_183_6
  have hr := e_183_6
  linear_combination hr

theorem publicBatchWrapper86_f3310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 31) = a (.wire 6 19) * a (.virt 959) := by
  have c12324 := (publicBatchWrapper86_copies385 a h).2.2.2.2.1
  have c12325 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.1
  have c12326 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.1
  have e_183_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_7
  simp only [← c12324, ← c12325, ← c12326] at e_183_7
  have hr := e_183_7
  linear_combination hr

theorem publicBatchWrapper86_f3311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 35) = a (.wire 6 19) * a (.virt 961) := by
  have c12327 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.1
  have c12328 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.1
  have c12329 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.1
  have e_183_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_8
  simp only [← c12327, ← c12328, ← c12329] at e_183_8
  have hr := e_183_8
  linear_combination hr

theorem publicBatchWrapper86_f3312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 39) = a (.wire 6 19) * a (.virt 962) := by
  have c12330 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12331 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12332 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_183_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_9
  simp only [← c12330, ← c12331, ← c12332] at e_183_9
  have hr := e_183_9
  linear_combination hr

theorem publicBatchWrapper86_f3313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 43) = a (.wire 6 19) * a (.virt 963) := by
  have c12333 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12334 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12335 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_183_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_10
  simp only [← c12333, ← c12334, ← c12335] at e_183_10
  have hr := e_183_10
  linear_combination hr

theorem publicBatchWrapper86_f3314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 47) = a (.wire 6 19) * a (.virt 964) := by
  have c12336 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12337 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12338 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_183_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_11
  simp only [← c12336, ← c12337, ← c12338] at e_183_11
  have hr := e_183_11
  linear_combination hr

theorem publicBatchWrapper86_f3315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 51) = a (.wire 6 19) * a (.virt 966) := by
  have c12339 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12340 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12341 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_183_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_12
  simp only [← c12339, ← c12340, ← c12341] at e_183_12
  have hr := e_183_12
  linear_combination hr

theorem publicBatchWrapper86_f3316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 55) = a (.wire 6 19) * a (.virt 967) := by
  have c12342 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12343 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12344 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_183_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_13
  simp only [← c12342, ← c12343, ← c12344] at e_183_13
  have hr := e_183_13
  linear_combination hr

theorem publicBatchWrapper86_f3317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 59) = a (.wire 6 19) * a (.virt 968) := by
  have c12345 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12346 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12347 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_183_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_14
  simp only [← c12345, ← c12346, ← c12347] at e_183_14
  have hr := e_183_14
  linear_combination hr

theorem publicBatchWrapper86_f3318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 63) = a (.wire 6 19) * a (.virt 969) := by
  have c12348 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12349 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12350 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_183_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_15
  simp only [← c12348, ← c12349, ← c12350] at e_183_15
  have hr := e_183_15
  linear_combination hr

theorem publicBatchWrapper86_f3319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 67) = a (.wire 6 55) * a (.virt 1011) := by
  have c12351 := (publicBatchWrapper86_copies385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12352 := (publicBatchWrapper86_copies386 a h).1
  have c12353 := (publicBatchWrapper86_copies386 a h).2.1
  have e_183_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_16
  simp only [← c12351, ← c12352, ← c12353] at e_183_16
  have hr := e_183_16
  linear_combination hr

theorem publicBatchWrapper86_f3320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 71) = a (.wire 6 55) * a (.virt 1012) := by
  have c12354 := (publicBatchWrapper86_copies386 a h).2.2.1
  have c12355 := (publicBatchWrapper86_copies386 a h).2.2.2.1
  have c12356 := (publicBatchWrapper86_copies386 a h).2.2.2.2.1
  have e_183_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_17
  simp only [← c12354, ← c12355, ← c12356] at e_183_17
  have hr := e_183_17
  linear_combination hr

theorem publicBatchWrapper86_f3321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 75) = a (.wire 6 55) * a (.virt 1013) := by
  have c12357 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.1
  have c12358 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.1
  have c12359 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.1
  have e_183_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_18
  simp only [← c12357, ← c12358, ← c12359] at e_183_18
  have hr := e_183_18
  linear_combination hr

theorem publicBatchWrapper86_f3322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 183 79) = a (.wire 6 55) * a (.virt 1014) := by
  have c12360 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.1
  have c12361 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.1
  have c12362 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_183_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row183 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_183_19
  simp only [← c12360, ← c12361, ← c12362] at e_183_19
  have hr := e_183_19
  linear_combination hr

theorem publicBatchWrapper86_f3323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 3) = a (.wire 6 55) * a (.virt 1016) := by
  have c12363 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12364 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12365 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_184_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_0
  simp only [← c12363, ← c12364, ← c12365] at e_184_0
  have hr := e_184_0
  linear_combination hr

theorem publicBatchWrapper86_f3324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 7) = a (.wire 6 55) * a (.virt 1017) := by
  have c12366 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12367 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12368 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_184_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_1
  simp only [← c12366, ← c12367, ← c12368] at e_184_1
  have hr := e_184_1
  linear_combination hr

theorem publicBatchWrapper86_f3325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 11) = a (.wire 6 55) * a (.virt 1018) := by
  have c12369 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12370 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12371 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_184_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_2
  simp only [← c12369, ← c12370, ← c12371] at e_184_2
  have hr := e_184_2
  linear_combination hr

theorem publicBatchWrapper86_f3326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 15) = a (.wire 6 55) * a (.virt 1019) := by
  have c12372 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12373 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12374 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_184_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_3
  simp only [← c12372, ← c12373, ← c12374] at e_184_3
  have hr := e_184_3
  linear_combination hr

theorem publicBatchWrapper86_f3327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 19) = a (.wire 6 55) * a (.virt 1021) := by
  have c12375 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12376 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12377 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_184_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_4
  simp only [← c12375, ← c12376, ← c12377] at e_184_4
  have hr := e_184_4
  linear_combination hr

theorem publicBatchWrapper86_f3328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 23) = a (.wire 6 55) * a (.virt 1022) := by
  have c12378 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12379 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12380 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_184_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_5
  simp only [← c12378, ← c12379, ← c12380] at e_184_5
  have hr := e_184_5
  linear_combination hr

theorem publicBatchWrapper86_f3329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 27) = a (.wire 6 55) * a (.virt 1023) := by
  have c12381 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12382 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12383 := (publicBatchWrapper86_copies386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_184_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_6
  simp only [← c12381, ← c12382, ← c12383] at e_184_6
  have hr := e_184_6
  linear_combination hr

theorem publicBatchWrapper86_f3330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 31) = a (.wire 6 55) * a (.virt 1024) := by
  have c12384 := (publicBatchWrapper86_copies387 a h).1
  have c12385 := (publicBatchWrapper86_copies387 a h).2.1
  have c12386 := (publicBatchWrapper86_copies387 a h).2.2.1
  have e_184_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_7
  simp only [← c12384, ← c12385, ← c12386] at e_184_7
  have hr := e_184_7
  linear_combination hr

theorem publicBatchWrapper86_f3331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 35) = a (.wire 6 55) * a (.virt 1026) := by
  have c12387 := (publicBatchWrapper86_copies387 a h).2.2.2.1
  have c12388 := (publicBatchWrapper86_copies387 a h).2.2.2.2.1
  have c12389 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.1
  have e_184_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_8
  simp only [← c12387, ← c12388, ← c12389] at e_184_8
  have hr := e_184_8
  linear_combination hr

theorem publicBatchWrapper86_f3332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 39) = a (.wire 6 55) * a (.virt 1027) := by
  have c12390 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.1
  have c12391 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.1
  have c12392 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.1
  have e_184_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_9
  simp only [← c12390, ← c12391, ← c12392] at e_184_9
  have hr := e_184_9
  linear_combination hr

theorem publicBatchWrapper86_f3333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 43) = a (.wire 6 55) * a (.virt 1028) := by
  have c12393 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.1
  have c12394 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12395 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_184_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_10
  simp only [← c12393, ← c12394, ← c12395] at e_184_10
  have hr := e_184_10
  linear_combination hr

theorem publicBatchWrapper86_f3334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 47) = a (.wire 6 55) * a (.virt 1029) := by
  have c12396 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12397 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12398 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_184_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_11
  simp only [← c12396, ← c12397, ← c12398] at e_184_11
  have hr := e_184_11
  linear_combination hr

theorem publicBatchWrapper86_f3335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 51) = a (.wire 6 55) * a (.virt 1031) := by
  have c12399 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12400 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12401 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_184_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_12
  simp only [← c12399, ← c12400, ← c12401] at e_184_12
  have hr := e_184_12
  linear_combination hr

theorem publicBatchWrapper86_f3336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 55) = a (.wire 6 55) * a (.virt 1032) := by
  have c12402 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12403 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12404 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_184_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_13
  simp only [← c12402, ← c12403, ← c12404] at e_184_13
  have hr := e_184_13
  linear_combination hr

theorem publicBatchWrapper86_f3337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 59) = a (.wire 6 55) * a (.virt 1033) := by
  have c12405 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12406 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12407 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_184_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_14
  simp only [← c12405, ← c12406, ← c12407] at e_184_14
  have hr := e_184_14
  linear_combination hr

theorem publicBatchWrapper86_f3338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 63) = a (.wire 6 55) * a (.virt 1034) := by
  have c12408 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12409 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12410 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_184_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_15
  simp only [← c12408, ← c12409, ← c12410] at e_184_15
  have hr := e_184_15
  linear_combination hr

theorem publicBatchWrapper86_f3339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 67) = a (.wire 6 55) * a (.virt 1036) := by
  have c12411 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12412 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12413 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_184_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_16
  simp only [← c12411, ← c12412, ← c12413] at e_184_16
  have hr := e_184_16
  linear_combination hr

theorem publicBatchWrapper86_f3340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 71) = a (.wire 6 55) * a (.virt 1037) := by
  have c12414 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12415 := (publicBatchWrapper86_copies387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12416 := (publicBatchWrapper86_copies388 a h).1
  have e_184_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_17
  simp only [← c12414, ← c12415, ← c12416] at e_184_17
  have hr := e_184_17
  linear_combination hr

theorem publicBatchWrapper86_f3341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 75) = a (.wire 6 55) * a (.virt 1038) := by
  have c12417 := (publicBatchWrapper86_copies388 a h).2.1
  have c12418 := (publicBatchWrapper86_copies388 a h).2.2.1
  have c12419 := (publicBatchWrapper86_copies388 a h).2.2.2.1
  have e_184_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_18
  simp only [← c12417, ← c12418, ← c12419] at e_184_18
  have hr := e_184_18
  linear_combination hr

theorem publicBatchWrapper86_f3342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 184 79) = a (.wire 6 55) * a (.virt 1039) := by
  have c12420 := (publicBatchWrapper86_copies388 a h).2.2.2.2.1
  have c12421 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.1
  have c12422 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.1
  have e_184_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row184 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_184_19
  simp only [← c12420, ← c12421, ← c12422] at e_184_19
  have hr := e_184_19
  linear_combination hr

theorem publicBatchWrapper86_f3343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 3) = a (.wire 6 55) * a (.virt 1041) := by
  have c12423 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.1
  have c12424 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.1
  have c12425 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.1
  have e_185_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_0
  simp only [← c12423, ← c12424, ← c12425] at e_185_0
  have hr := e_185_0
  linear_combination hr

theorem publicBatchWrapper86_f3344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 7) = a (.wire 6 55) * a (.virt 1042) := by
  have c12426 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12427 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12428 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_185_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_1
  simp only [← c12426, ← c12427, ← c12428] at e_185_1
  have hr := e_185_1
  linear_combination hr

theorem publicBatchWrapper86_f3345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 11) = a (.wire 6 55) * a (.virt 1043) := by
  have c12429 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12430 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12431 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_185_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_2
  simp only [← c12429, ← c12430, ← c12431] at e_185_2
  have hr := e_185_2
  linear_combination hr

theorem publicBatchWrapper86_f3346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 15) = a (.wire 6 55) * a (.virt 1044) := by
  have c12432 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12433 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12434 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_185_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_3
  simp only [← c12432, ← c12433, ← c12434] at e_185_3
  have hr := e_185_3
  linear_combination hr

theorem publicBatchWrapper86_f3347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 19) = a (.wire 6 55) * a (.virt 1046) := by
  have c12435 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12436 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12437 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_185_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_4
  simp only [← c12435, ← c12436, ← c12437] at e_185_4
  have hr := e_185_4
  linear_combination hr

theorem publicBatchWrapper86_f3348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 23) = a (.wire 6 55) * a (.virt 1047) := by
  have c12438 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12439 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12440 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_185_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_5
  simp only [← c12438, ← c12439, ← c12440] at e_185_5
  have hr := e_185_5
  linear_combination hr

theorem publicBatchWrapper86_f3349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 27) = a (.wire 6 55) * a (.virt 1048) := by
  have c12441 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12442 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12443 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_185_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_6
  simp only [← c12441, ← c12442, ← c12443] at e_185_6
  have hr := e_185_6
  linear_combination hr

theorem publicBatchWrapper86_f3350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 31) = a (.wire 6 55) * a (.virt 1049) := by
  have c12444 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12445 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12446 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_185_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_7
  simp only [← c12444, ← c12445, ← c12446] at e_185_7
  have hr := e_185_7
  linear_combination hr

theorem publicBatchWrapper86_f3351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 35) = a (.wire 6 55) * a (.virt 1051) := by
  have c12447 := (publicBatchWrapper86_copies388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12448 := (publicBatchWrapper86_copies389 a h).1
  have c12449 := (publicBatchWrapper86_copies389 a h).2.1
  have e_185_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_8
  simp only [← c12447, ← c12448, ← c12449] at e_185_8
  have hr := e_185_8
  linear_combination hr

theorem publicBatchWrapper86_f3352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 39) = a (.wire 6 55) * a (.virt 1052) := by
  have c12450 := (publicBatchWrapper86_copies389 a h).2.2.1
  have c12451 := (publicBatchWrapper86_copies389 a h).2.2.2.1
  have c12452 := (publicBatchWrapper86_copies389 a h).2.2.2.2.1
  have e_185_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_9
  simp only [← c12450, ← c12451, ← c12452] at e_185_9
  have hr := e_185_9
  linear_combination hr

theorem publicBatchWrapper86_f3353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 43) = a (.wire 6 55) * a (.virt 1053) := by
  have c12453 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.1
  have c12454 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.1
  have c12455 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.1
  have e_185_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_10
  simp only [← c12453, ← c12454, ← c12455] at e_185_10
  have hr := e_185_10
  linear_combination hr

theorem publicBatchWrapper86_f3354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 47) = a (.wire 6 55) * a (.virt 1054) := by
  have c12456 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.1
  have c12457 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.1
  have c12458 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_185_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_11
  simp only [← c12456, ← c12457, ← c12458] at e_185_11
  have hr := e_185_11
  linear_combination hr

theorem publicBatchWrapper86_f3355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 51) = a (.wire 6 55) * a (.virt 1056) := by
  have c12459 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12460 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12461 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_185_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_12
  simp only [← c12459, ← c12460, ← c12461] at e_185_12
  have hr := e_185_12
  linear_combination hr

theorem publicBatchWrapper86_f3356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 55) = a (.wire 6 55) * a (.virt 1057) := by
  have c12462 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12463 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12464 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_185_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_13
  simp only [← c12462, ← c12463, ← c12464] at e_185_13
  have hr := e_185_13
  linear_combination hr

theorem publicBatchWrapper86_f3357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 59) = a (.wire 6 55) * a (.virt 1058) := by
  have c12465 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12466 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12467 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_185_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_14
  simp only [← c12465, ← c12466, ← c12467] at e_185_14
  have hr := e_185_14
  linear_combination hr

theorem publicBatchWrapper86_f3358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 63) = a (.wire 6 55) * a (.virt 1059) := by
  have c12468 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12469 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12470 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_185_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_15
  simp only [← c12468, ← c12469, ← c12470] at e_185_15
  have hr := e_185_15
  linear_combination hr

theorem publicBatchWrapper86_f3359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 67) = a (.wire 6 55) * a (.virt 1061) := by
  have c12471 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12472 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12473 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_185_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_16
  simp only [← c12471, ← c12472, ← c12473] at e_185_16
  have hr := e_185_16
  linear_combination hr

theorem publicBatchWrapper86_f3360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 71) = a (.wire 6 55) * a (.virt 1062) := by
  have c12474 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12475 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12476 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_185_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_17
  simp only [← c12474, ← c12475, ← c12476] at e_185_17
  have hr := e_185_17
  linear_combination hr

theorem publicBatchWrapper86_f3361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 75) = a (.wire 6 55) * a (.virt 1063) := by
  have c12477 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12478 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12479 := (publicBatchWrapper86_copies389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_185_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_18
  simp only [← c12477, ← c12478, ← c12479] at e_185_18
  have hr := e_185_18
  linear_combination hr

theorem publicBatchWrapper86_f3362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 185 79) = a (.wire 6 55) * a (.virt 1064) := by
  have c12480 := (publicBatchWrapper86_copies390 a h).1
  have c12481 := (publicBatchWrapper86_copies390 a h).2.1
  have c12482 := (publicBatchWrapper86_copies390 a h).2.2.1
  have e_185_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row185 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_185_19
  simp only [← c12480, ← c12481, ← c12482] at e_185_19
  have hr := e_185_19
  linear_combination hr

theorem publicBatchWrapper86_f3363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 3) = a (.wire 6 55) * a (.virt 1066) := by
  have c12483 := (publicBatchWrapper86_copies390 a h).2.2.2.1
  have c12484 := (publicBatchWrapper86_copies390 a h).2.2.2.2.1
  have c12485 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.1
  have e_186_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_0
  simp only [← c12483, ← c12484, ← c12485] at e_186_0
  have hr := e_186_0
  linear_combination hr

theorem publicBatchWrapper86_f3364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 7) = a (.wire 6 55) * a (.virt 1067) := by
  have c12486 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.1
  have c12487 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.1
  have c12488 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.1
  have e_186_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_1
  simp only [← c12486, ← c12487, ← c12488] at e_186_1
  have hr := e_186_1
  linear_combination hr

theorem publicBatchWrapper86_f3365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 11) = a (.wire 6 55) * a (.virt 1068) := by
  have c12489 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.1
  have c12490 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12491 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_186_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_2
  simp only [← c12489, ← c12490, ← c12491] at e_186_2
  have hr := e_186_2
  linear_combination hr

theorem publicBatchWrapper86_f3366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 15) = a (.wire 6 55) * a (.virt 1069) := by
  have c12492 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12493 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12494 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_186_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_3
  simp only [← c12492, ← c12493, ← c12494] at e_186_3
  have hr := e_186_3
  linear_combination hr

theorem publicBatchWrapper86_f3367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 19) = a (.wire 6 55) * a (.virt 1071) := by
  have c12495 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12496 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12497 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_186_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_4
  simp only [← c12495, ← c12496, ← c12497] at e_186_4
  have hr := e_186_4
  linear_combination hr

theorem publicBatchWrapper86_f3368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 23) = a (.wire 6 55) * a (.virt 1072) := by
  have c12498 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12499 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12500 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_186_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_5
  simp only [← c12498, ← c12499, ← c12500] at e_186_5
  have hr := e_186_5
  linear_combination hr

theorem publicBatchWrapper86_f3369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 27) = a (.wire 6 55) * a (.virt 1073) := by
  have c12501 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12502 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12503 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_186_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_6
  simp only [← c12501, ← c12502, ← c12503] at e_186_6
  have hr := e_186_6
  linear_combination hr

theorem publicBatchWrapper86_f3370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 31) = a (.wire 6 55) * a (.virt 1074) := by
  have c12504 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12505 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12506 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_186_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_7
  simp only [← c12504, ← c12505, ← c12506] at e_186_7
  have hr := e_186_7
  linear_combination hr

theorem publicBatchWrapper86_f3371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 35) = a (.wire 6 55) * a (.virt 1076) := by
  have c12507 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12508 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12509 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_186_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_8
  simp only [← c12507, ← c12508, ← c12509] at e_186_8
  have hr := e_186_8
  linear_combination hr

theorem publicBatchWrapper86_f3372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 39) = a (.wire 6 55) * a (.virt 1077) := by
  have c12510 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12511 := (publicBatchWrapper86_copies390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12512 := (publicBatchWrapper86_copies391 a h).1
  have e_186_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_9
  simp only [← c12510, ← c12511, ← c12512] at e_186_9
  have hr := e_186_9
  linear_combination hr

theorem publicBatchWrapper86_f3373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 43) = a (.wire 6 55) * a (.virt 1078) := by
  have c12513 := (publicBatchWrapper86_copies391 a h).2.1
  have c12514 := (publicBatchWrapper86_copies391 a h).2.2.1
  have c12515 := (publicBatchWrapper86_copies391 a h).2.2.2.1
  have e_186_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_10
  simp only [← c12513, ← c12514, ← c12515] at e_186_10
  have hr := e_186_10
  linear_combination hr

theorem publicBatchWrapper86_f3374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 47) = a (.wire 6 55) * a (.virt 1079) := by
  have c12516 := (publicBatchWrapper86_copies391 a h).2.2.2.2.1
  have c12517 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.1
  have c12518 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.1
  have e_186_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_11
  simp only [← c12516, ← c12517, ← c12518] at e_186_11
  have hr := e_186_11
  linear_combination hr

theorem publicBatchWrapper86_f3375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 51) = a (.wire 6 55) * a (.virt 1081) := by
  have c12519 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.1
  have c12520 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.1
  have c12521 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.1
  have e_186_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_12
  simp only [← c12519, ← c12520, ← c12521] at e_186_12
  have hr := e_186_12
  linear_combination hr

theorem publicBatchWrapper86_f3376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 55) = a (.wire 6 55) * a (.virt 1082) := by
  have c12522 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12523 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12524 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_186_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_13
  simp only [← c12522, ← c12523, ← c12524] at e_186_13
  have hr := e_186_13
  linear_combination hr

theorem publicBatchWrapper86_f3377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 59) = a (.wire 6 55) * a (.virt 1083) := by
  have c12525 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12526 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12527 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_186_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_14
  simp only [← c12525, ← c12526, ← c12527] at e_186_14
  have hr := e_186_14
  linear_combination hr

theorem publicBatchWrapper86_f3378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 63) = a (.wire 6 55) * a (.virt 1084) := by
  have c12528 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12529 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12530 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_186_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_15
  simp only [← c12528, ← c12529, ← c12530] at e_186_15
  have hr := e_186_15
  linear_combination hr

theorem publicBatchWrapper86_f3379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 67) = a (.wire 6 55) * a (.virt 1086) := by
  have c12531 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12532 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12533 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_186_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_16
  simp only [← c12531, ← c12532, ← c12533] at e_186_16
  have hr := e_186_16
  linear_combination hr

theorem publicBatchWrapper86_f3380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 71) = a (.wire 6 55) * a (.virt 1087) := by
  have c12534 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12535 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12536 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_186_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_17
  simp only [← c12534, ← c12535, ← c12536] at e_186_17
  have hr := e_186_17
  linear_combination hr

theorem publicBatchWrapper86_f3381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 75) = a (.wire 6 55) * a (.virt 1088) := by
  have c12537 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12538 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12539 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_186_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_18
  simp only [← c12537, ← c12538, ← c12539] at e_186_18
  have hr := e_186_18
  linear_combination hr

theorem publicBatchWrapper86_f3382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 186 79) = a (.wire 6 55) * a (.virt 1089) := by
  have c12540 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12541 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12542 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_186_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row186 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_186_19
  simp only [← c12540, ← c12541, ← c12542] at e_186_19
  have hr := e_186_19
  linear_combination hr

theorem publicBatchWrapper86_f3383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 3) = a (.wire 6 55) * a (.virt 1091) := by
  have c12543 := (publicBatchWrapper86_copies391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12544 := (publicBatchWrapper86_copies392 a h).1
  have c12545 := (publicBatchWrapper86_copies392 a h).2.1
  have e_187_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_0
  simp only [← c12543, ← c12544, ← c12545] at e_187_0
  have hr := e_187_0
  linear_combination hr

theorem publicBatchWrapper86_f3384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 7) = a (.wire 6 55) * a (.virt 1092) := by
  have c12546 := (publicBatchWrapper86_copies392 a h).2.2.1
  have c12547 := (publicBatchWrapper86_copies392 a h).2.2.2.1
  have c12548 := (publicBatchWrapper86_copies392 a h).2.2.2.2.1
  have e_187_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_1
  simp only [← c12546, ← c12547, ← c12548] at e_187_1
  have hr := e_187_1
  linear_combination hr

theorem publicBatchWrapper86_f3385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 11) = a (.wire 6 55) * a (.virt 1093) := by
  have c12549 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.1
  have c12550 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.1
  have c12551 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.1
  have e_187_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_2
  simp only [← c12549, ← c12550, ← c12551] at e_187_2
  have hr := e_187_2
  linear_combination hr

theorem publicBatchWrapper86_f3386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 15) = a (.wire 6 55) * a (.virt 1094) := by
  have c12552 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.1
  have c12553 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.1
  have c12554 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_187_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_3
  simp only [← c12552, ← c12553, ← c12554] at e_187_3
  have hr := e_187_3
  linear_combination hr

theorem publicBatchWrapper86_f3387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 19) = a (.wire 6 55) * a (.virt 1096) := by
  have c12555 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12556 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12557 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_187_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_4
  simp only [← c12555, ← c12556, ← c12557] at e_187_4
  have hr := e_187_4
  linear_combination hr

theorem publicBatchWrapper86_f3388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 23) = a (.wire 6 55) * a (.virt 1097) := by
  have c12558 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12559 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12560 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_187_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_5
  simp only [← c12558, ← c12559, ← c12560] at e_187_5
  have hr := e_187_5
  linear_combination hr

theorem publicBatchWrapper86_f3389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 27) = a (.wire 6 55) * a (.virt 1098) := by
  have c12561 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12562 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12563 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_187_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_6
  simp only [← c12561, ← c12562, ← c12563] at e_187_6
  have hr := e_187_6
  linear_combination hr

theorem publicBatchWrapper86_f3390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 31) = a (.wire 6 55) * a (.virt 1099) := by
  have c12564 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12565 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12566 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_187_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_7
  simp only [← c12564, ← c12565, ← c12566] at e_187_7
  have hr := e_187_7
  linear_combination hr

theorem publicBatchWrapper86_f3391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 35) = a (.wire 6 55) * a (.virt 1101) := by
  have c12567 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12568 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12569 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_187_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_8
  simp only [← c12567, ← c12568, ← c12569] at e_187_8
  have hr := e_187_8
  linear_combination hr

theorem publicBatchWrapper86_f3392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 39) = a (.wire 6 55) * a (.virt 1102) := by
  have c12570 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12571 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12572 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_187_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_9
  simp only [← c12570, ← c12571, ← c12572] at e_187_9
  have hr := e_187_9
  linear_combination hr

theorem publicBatchWrapper86_f3393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 43) = a (.wire 6 55) * a (.virt 1103) := by
  have c12573 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12574 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12575 := (publicBatchWrapper86_copies392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_187_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_10
  simp only [← c12573, ← c12574, ← c12575] at e_187_10
  have hr := e_187_10
  linear_combination hr

theorem publicBatchWrapper86_f3394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 47) = a (.wire 6 55) * a (.virt 1104) := by
  have c12576 := (publicBatchWrapper86_copies393 a h).1
  have c12577 := (publicBatchWrapper86_copies393 a h).2.1
  have c12578 := (publicBatchWrapper86_copies393 a h).2.2.1
  have e_187_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_11
  simp only [← c12576, ← c12577, ← c12578] at e_187_11
  have hr := e_187_11
  linear_combination hr

theorem publicBatchWrapper86_f3395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 51) = a (.wire 6 55) * a (.virt 1106) := by
  have c12579 := (publicBatchWrapper86_copies393 a h).2.2.2.1
  have c12580 := (publicBatchWrapper86_copies393 a h).2.2.2.2.1
  have c12581 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.1
  have e_187_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_12
  simp only [← c12579, ← c12580, ← c12581] at e_187_12
  have hr := e_187_12
  linear_combination hr

theorem publicBatchWrapper86_f3396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 55) = a (.wire 6 55) * a (.virt 1107) := by
  have c12582 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.1
  have c12583 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.1
  have c12584 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.1
  have e_187_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_13
  simp only [← c12582, ← c12583, ← c12584] at e_187_13
  have hr := e_187_13
  linear_combination hr

theorem publicBatchWrapper86_f3397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 59) = a (.wire 6 55) * a (.virt 1108) := by
  have c12585 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.1
  have c12586 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12587 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_187_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_14
  simp only [← c12585, ← c12586, ← c12587] at e_187_14
  have hr := e_187_14
  linear_combination hr

theorem publicBatchWrapper86_f3398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 63) = a (.wire 6 55) * a (.virt 1109) := by
  have c12588 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12589 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12590 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_187_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_15
  simp only [← c12588, ← c12589, ← c12590] at e_187_15
  have hr := e_187_15
  linear_combination hr

theorem publicBatchWrapper86_f3399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 67) = a (.wire 6 55) * a (.virt 1111) := by
  have c12591 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12592 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12593 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_187_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_16
  simp only [← c12591, ← c12592, ← c12593] at e_187_16
  have hr := e_187_16
  linear_combination hr

theorem publicBatchWrapper86_f3400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 71) = a (.wire 6 55) * a (.virt 1112) := by
  have c12594 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12595 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12596 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_187_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_17
  simp only [← c12594, ← c12595, ← c12596] at e_187_17
  have hr := e_187_17
  linear_combination hr

theorem publicBatchWrapper86_f3401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 75) = a (.wire 6 55) * a (.virt 1113) := by
  have c12597 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12598 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12599 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_187_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_18
  simp only [← c12597, ← c12598, ← c12599] at e_187_18
  have hr := e_187_18
  linear_combination hr

theorem publicBatchWrapper86_f3402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 187 79) = a (.wire 6 55) * a (.virt 1114) := by
  have c12600 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12601 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12602 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_187_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row187 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_187_19
  simp only [← c12600, ← c12601, ← c12602] at e_187_19
  have hr := e_187_19
  linear_combination hr

theorem publicBatchWrapper86_f3403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 3) = a (.wire 6 55) * a (.virt 1116) := by
  have c12603 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12604 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12605 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_188_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_0
  simp only [← c12603, ← c12604, ← c12605] at e_188_0
  have hr := e_188_0
  linear_combination hr

theorem publicBatchWrapper86_f3404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 7) = a (.wire 6 55) * a (.virt 1117) := by
  have c12606 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12607 := (publicBatchWrapper86_copies393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12608 := (publicBatchWrapper86_copies394 a h).1
  have e_188_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_1
  simp only [← c12606, ← c12607, ← c12608] at e_188_1
  have hr := e_188_1
  linear_combination hr

theorem publicBatchWrapper86_f3405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 11) = a (.wire 6 55) * a (.virt 1118) := by
  have c12609 := (publicBatchWrapper86_copies394 a h).2.1
  have c12610 := (publicBatchWrapper86_copies394 a h).2.2.1
  have c12611 := (publicBatchWrapper86_copies394 a h).2.2.2.1
  have e_188_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_2
  simp only [← c12609, ← c12610, ← c12611] at e_188_2
  have hr := e_188_2
  linear_combination hr

theorem publicBatchWrapper86_f3406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 15) = a (.wire 6 55) * a (.virt 1119) := by
  have c12612 := (publicBatchWrapper86_copies394 a h).2.2.2.2.1
  have c12613 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.1
  have c12614 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.1
  have e_188_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_3
  simp only [← c12612, ← c12613, ← c12614] at e_188_3
  have hr := e_188_3
  linear_combination hr

theorem publicBatchWrapper86_f3407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 19) = a (.wire 6 55) * a (.virt 1121) := by
  have c12615 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.1
  have c12616 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.1
  have c12617 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.1
  have e_188_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_4
  simp only [← c12615, ← c12616, ← c12617] at e_188_4
  have hr := e_188_4
  linear_combination hr

theorem publicBatchWrapper86_f3408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 23) = a (.wire 6 55) * a (.virt 1122) := by
  have c12618 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12619 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12620 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_188_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_5
  simp only [← c12618, ← c12619, ← c12620] at e_188_5
  have hr := e_188_5
  linear_combination hr

theorem publicBatchWrapper86_f3409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 27) = a (.wire 6 55) * a (.virt 1123) := by
  have c12621 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12622 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12623 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_188_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_6
  simp only [← c12621, ← c12622, ← c12623] at e_188_6
  have hr := e_188_6
  linear_combination hr

theorem publicBatchWrapper86_f3410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 31) = a (.wire 6 55) * a (.virt 1124) := by
  have c12624 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12625 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12626 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_188_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_7
  simp only [← c12624, ← c12625, ← c12626] at e_188_7
  have hr := e_188_7
  linear_combination hr

theorem publicBatchWrapper86_f3411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 35) = a (.wire 6 55) * a (.virt 1126) := by
  have c12627 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12628 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12629 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_188_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_8
  simp only [← c12627, ← c12628, ← c12629] at e_188_8
  have hr := e_188_8
  linear_combination hr

theorem publicBatchWrapper86_f3412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 39) = a (.wire 6 55) * a (.virt 1127) := by
  have c12630 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12631 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12632 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_188_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_9
  simp only [← c12630, ← c12631, ← c12632] at e_188_9
  have hr := e_188_9
  linear_combination hr

theorem publicBatchWrapper86_f3413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 43) = a (.wire 6 55) * a (.virt 1128) := by
  have c12633 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12634 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12635 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_188_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_10
  simp only [← c12633, ← c12634, ← c12635] at e_188_10
  have hr := e_188_10
  linear_combination hr

theorem publicBatchWrapper86_f3414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 47) = a (.wire 6 55) * a (.virt 1129) := by
  have c12636 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12637 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12638 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_188_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_11
  simp only [← c12636, ← c12637, ← c12638] at e_188_11
  have hr := e_188_11
  linear_combination hr

theorem publicBatchWrapper86_f3415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 51) = a (.wire 6 55) * a (.virt 1131) := by
  have c12639 := (publicBatchWrapper86_copies394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12640 := (publicBatchWrapper86_copies395 a h).1
  have c12641 := (publicBatchWrapper86_copies395 a h).2.1
  have e_188_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_12
  simp only [← c12639, ← c12640, ← c12641] at e_188_12
  have hr := e_188_12
  linear_combination hr

theorem publicBatchWrapper86_f3416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 55) = a (.wire 6 55) * a (.virt 1132) := by
  have c12642 := (publicBatchWrapper86_copies395 a h).2.2.1
  have c12643 := (publicBatchWrapper86_copies395 a h).2.2.2.1
  have c12644 := (publicBatchWrapper86_copies395 a h).2.2.2.2.1
  have e_188_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_13
  simp only [← c12642, ← c12643, ← c12644] at e_188_13
  have hr := e_188_13
  linear_combination hr

theorem publicBatchWrapper86_f3417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 59) = a (.wire 6 55) * a (.virt 1133) := by
  have c12645 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.1
  have c12646 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.1
  have c12647 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.1
  have e_188_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_14
  simp only [← c12645, ← c12646, ← c12647] at e_188_14
  have hr := e_188_14
  linear_combination hr

theorem publicBatchWrapper86_f3418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 63) = a (.wire 6 55) * a (.virt 1134) := by
  have c12648 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.1
  have c12649 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.1
  have c12650 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_188_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_15
  simp only [← c12648, ← c12649, ← c12650] at e_188_15
  have hr := e_188_15
  linear_combination hr

theorem publicBatchWrapper86_f3419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 67) = a (.wire 6 55) * a (.virt 1136) := by
  have c12651 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12652 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12653 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_188_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_16
  simp only [← c12651, ← c12652, ← c12653] at e_188_16
  have hr := e_188_16
  linear_combination hr

theorem publicBatchWrapper86_f3420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 71) = a (.wire 6 55) * a (.virt 1137) := by
  have c12654 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12655 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12656 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_188_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_17
  simp only [← c12654, ← c12655, ← c12656] at e_188_17
  have hr := e_188_17
  linear_combination hr

theorem publicBatchWrapper86_f3421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 75) = a (.wire 6 55) * a (.virt 1138) := by
  have c12657 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12658 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12659 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_188_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_18
  simp only [← c12657, ← c12658, ← c12659] at e_188_18
  have hr := e_188_18
  linear_combination hr

theorem publicBatchWrapper86_f3422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 188 79) = a (.wire 6 55) * a (.virt 1139) := by
  have c12660 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12661 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12662 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_188_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row188 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_188_19
  simp only [← c12660, ← c12661, ← c12662] at e_188_19
  have hr := e_188_19
  linear_combination hr

theorem publicBatchWrapper86_f3423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 3) = a (.wire 6 55) * a (.virt 1141) := by
  have c12663 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12664 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12665 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_189_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_0
  simp only [← c12663, ← c12664, ← c12665] at e_189_0
  have hr := e_189_0
  linear_combination hr

theorem publicBatchWrapper86_f3424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 7) = a (.wire 6 55) * a (.virt 1142) := by
  have c12666 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12667 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12668 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_189_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_1
  simp only [← c12666, ← c12667, ← c12668] at e_189_1
  have hr := e_189_1
  linear_combination hr

theorem publicBatchWrapper86_f3425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 11) = a (.wire 6 55) * a (.virt 1143) := by
  have c12669 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12670 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12671 := (publicBatchWrapper86_copies395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_189_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_2
  simp only [← c12669, ← c12670, ← c12671] at e_189_2
  have hr := e_189_2
  linear_combination hr

theorem publicBatchWrapper86_f3426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 15) = a (.wire 6 55) * a (.virt 1144) := by
  have c12672 := (publicBatchWrapper86_copies396 a h).1
  have c12673 := (publicBatchWrapper86_copies396 a h).2.1
  have c12674 := (publicBatchWrapper86_copies396 a h).2.2.1
  have e_189_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_3
  simp only [← c12672, ← c12673, ← c12674] at e_189_3
  have hr := e_189_3
  linear_combination hr

theorem publicBatchWrapper86_f3427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 19) = a (.wire 6 55) * a (.virt 1146) := by
  have c12675 := (publicBatchWrapper86_copies396 a h).2.2.2.1
  have c12676 := (publicBatchWrapper86_copies396 a h).2.2.2.2.1
  have c12677 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.1
  have e_189_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_4
  simp only [← c12675, ← c12676, ← c12677] at e_189_4
  have hr := e_189_4
  linear_combination hr

theorem publicBatchWrapper86_f3428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 23) = a (.wire 6 55) * a (.virt 1147) := by
  have c12678 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.1
  have c12679 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.1
  have c12680 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.1
  have e_189_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_5
  simp only [← c12678, ← c12679, ← c12680] at e_189_5
  have hr := e_189_5
  linear_combination hr

theorem publicBatchWrapper86_f3429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 27) = a (.wire 6 55) * a (.virt 1148) := by
  have c12681 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.1
  have c12682 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12683 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_189_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_6
  simp only [← c12681, ← c12682, ← c12683] at e_189_6
  have hr := e_189_6
  linear_combination hr

theorem publicBatchWrapper86_f3430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 31) = a (.wire 6 55) * a (.virt 1149) := by
  have c12684 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12685 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12686 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_189_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_7
  simp only [← c12684, ← c12685, ← c12686] at e_189_7
  have hr := e_189_7
  linear_combination hr

theorem publicBatchWrapper86_f3431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 35) = a (.wire 6 55) * a (.virt 1151) := by
  have c12687 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12688 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12689 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_189_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_8
  simp only [← c12687, ← c12688, ← c12689] at e_189_8
  have hr := e_189_8
  linear_combination hr

theorem publicBatchWrapper86_f3432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 39) = a (.wire 6 55) * a (.virt 1152) := by
  have c12690 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12691 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12692 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_189_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_9
  simp only [← c12690, ← c12691, ← c12692] at e_189_9
  have hr := e_189_9
  linear_combination hr

theorem publicBatchWrapper86_f3433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 43) = a (.wire 6 55) * a (.virt 1153) := by
  have c12693 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12694 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12695 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_189_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_10
  simp only [← c12693, ← c12694, ← c12695] at e_189_10
  have hr := e_189_10
  linear_combination hr

theorem publicBatchWrapper86_f3434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 47) = a (.wire 6 55) * a (.virt 1154) := by
  have c12696 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12697 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12698 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_189_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_11
  simp only [← c12696, ← c12697, ← c12698] at e_189_11
  have hr := e_189_11
  linear_combination hr

theorem publicBatchWrapper86_f3435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 51) = a (.wire 6 55) * a (.virt 1156) := by
  have c12699 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12700 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12701 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_189_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_12
  simp only [← c12699, ← c12700, ← c12701] at e_189_12
  have hr := e_189_12
  linear_combination hr

theorem publicBatchWrapper86_f3436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 55) = a (.wire 6 55) * a (.virt 1157) := by
  have c12702 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12703 := (publicBatchWrapper86_copies396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12704 := (publicBatchWrapper86_copies397 a h).1
  have e_189_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_13
  simp only [← c12702, ← c12703, ← c12704] at e_189_13
  have hr := e_189_13
  linear_combination hr

theorem publicBatchWrapper86_f3437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 59) = a (.wire 6 55) * a (.virt 1158) := by
  have c12705 := (publicBatchWrapper86_copies397 a h).2.1
  have c12706 := (publicBatchWrapper86_copies397 a h).2.2.1
  have c12707 := (publicBatchWrapper86_copies397 a h).2.2.2.1
  have e_189_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_14
  simp only [← c12705, ← c12706, ← c12707] at e_189_14
  have hr := e_189_14
  linear_combination hr

theorem publicBatchWrapper86_f3438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 63) = a (.wire 6 55) * a (.virt 1159) := by
  have c12708 := (publicBatchWrapper86_copies397 a h).2.2.2.2.1
  have c12709 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.1
  have c12710 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.1
  have e_189_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_15
  simp only [← c12708, ← c12709, ← c12710] at e_189_15
  have hr := e_189_15
  linear_combination hr

theorem publicBatchWrapper86_f3439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 67) = a (.wire 6 55) * a (.virt 1161) := by
  have c12711 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.1
  have c12712 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.1
  have c12713 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.1
  have e_189_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_16
  simp only [← c12711, ← c12712, ← c12713] at e_189_16
  have hr := e_189_16
  linear_combination hr

theorem publicBatchWrapper86_f3440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 71) = a (.wire 6 55) * a (.virt 1162) := by
  have c12714 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12715 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12716 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_189_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_17
  simp only [← c12714, ← c12715, ← c12716] at e_189_17
  have hr := e_189_17
  linear_combination hr

theorem publicBatchWrapper86_f3441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 75) = a (.wire 6 55) * a (.virt 1163) := by
  have c12717 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12718 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12719 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_189_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_18
  simp only [← c12717, ← c12718, ← c12719] at e_189_18
  have hr := e_189_18
  linear_combination hr

theorem publicBatchWrapper86_f3442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 189 79) = a (.wire 6 55) * a (.virt 1164) := by
  have c12720 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12721 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12722 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_189_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row189 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_189_19
  simp only [← c12720, ← c12721, ← c12722] at e_189_19
  have hr := e_189_19
  linear_combination hr

theorem publicBatchWrapper86_f3443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 3) = a (.wire 6 55) * a (.virt 1166) := by
  have c12723 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12724 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12725 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_190_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_0
  simp only [← c12723, ← c12724, ← c12725] at e_190_0
  have hr := e_190_0
  linear_combination hr

theorem publicBatchWrapper86_f3444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 7) = a (.wire 6 55) * a (.virt 1167) := by
  have c12726 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12727 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12728 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_190_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_1
  simp only [← c12726, ← c12727, ← c12728] at e_190_1
  have hr := e_190_1
  linear_combination hr

theorem publicBatchWrapper86_f3445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 11) = a (.wire 6 55) * a (.virt 1168) := by
  have c12729 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12730 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12731 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_190_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_2
  simp only [← c12729, ← c12730, ← c12731] at e_190_2
  have hr := e_190_2
  linear_combination hr

theorem publicBatchWrapper86_f3446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 15) = a (.wire 6 55) * a (.virt 1169) := by
  have c12732 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12733 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12734 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_190_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_3
  simp only [← c12732, ← c12733, ← c12734] at e_190_3
  have hr := e_190_3
  linear_combination hr

theorem publicBatchWrapper86_f3447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 19) = a (.wire 8 11) * a (.virt 1211) := by
  have c12735 := (publicBatchWrapper86_copies397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12736 := (publicBatchWrapper86_copies398 a h).1
  have c12737 := (publicBatchWrapper86_copies398 a h).2.1
  have e_190_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_4
  simp only [← c12735, ← c12736, ← c12737] at e_190_4
  have hr := e_190_4
  linear_combination hr

theorem publicBatchWrapper86_f3448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 23) = a (.wire 8 11) * a (.virt 1212) := by
  have c12738 := (publicBatchWrapper86_copies398 a h).2.2.1
  have c12739 := (publicBatchWrapper86_copies398 a h).2.2.2.1
  have c12740 := (publicBatchWrapper86_copies398 a h).2.2.2.2.1
  have e_190_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_5
  simp only [← c12738, ← c12739, ← c12740] at e_190_5
  have hr := e_190_5
  linear_combination hr

theorem publicBatchWrapper86_f3449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 27) = a (.wire 8 11) * a (.virt 1213) := by
  have c12741 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.1
  have c12742 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.1
  have c12743 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.1
  have e_190_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_6
  simp only [← c12741, ← c12742, ← c12743] at e_190_6
  have hr := e_190_6
  linear_combination hr

theorem publicBatchWrapper86_f3450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 31) = a (.wire 8 11) * a (.virt 1214) := by
  have c12744 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.1
  have c12745 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.1
  have c12746 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_190_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_7
  simp only [← c12744, ← c12745, ← c12746] at e_190_7
  have hr := e_190_7
  linear_combination hr

theorem publicBatchWrapper86_f3451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 35) = a (.wire 8 11) * a (.virt 1216) := by
  have c12747 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12748 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12749 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_190_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_8
  simp only [← c12747, ← c12748, ← c12749] at e_190_8
  have hr := e_190_8
  linear_combination hr

theorem publicBatchWrapper86_f3452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 39) = a (.wire 8 11) * a (.virt 1217) := by
  have c12750 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12751 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12752 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_190_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_9
  simp only [← c12750, ← c12751, ← c12752] at e_190_9
  have hr := e_190_9
  linear_combination hr

theorem publicBatchWrapper86_f3453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 43) = a (.wire 8 11) * a (.virt 1218) := by
  have c12753 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12754 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12755 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_190_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_10
  simp only [← c12753, ← c12754, ← c12755] at e_190_10
  have hr := e_190_10
  linear_combination hr

theorem publicBatchWrapper86_f3454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 47) = a (.wire 8 11) * a (.virt 1219) := by
  have c12756 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12757 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12758 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_190_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_11
  simp only [← c12756, ← c12757, ← c12758] at e_190_11
  have hr := e_190_11
  linear_combination hr

theorem publicBatchWrapper86_f3455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 51) = a (.wire 8 11) * a (.virt 1221) := by
  have c12759 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12760 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12761 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_190_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_12
  simp only [← c12759, ← c12760, ← c12761] at e_190_12
  have hr := e_190_12
  linear_combination hr

theorem publicBatchWrapper86_f3456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 55) = a (.wire 8 11) * a (.virt 1222) := by
  have c12762 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12763 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12764 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_190_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_13
  simp only [← c12762, ← c12763, ← c12764] at e_190_13
  have hr := e_190_13
  linear_combination hr

theorem publicBatchWrapper86_f3457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 59) = a (.wire 8 11) * a (.virt 1223) := by
  have c12765 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12766 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12767 := (publicBatchWrapper86_copies398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_190_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_14
  simp only [← c12765, ← c12766, ← c12767] at e_190_14
  have hr := e_190_14
  linear_combination hr

theorem publicBatchWrapper86_f3458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 63) = a (.wire 8 11) * a (.virt 1224) := by
  have c12768 := (publicBatchWrapper86_copies399 a h).1
  have c12769 := (publicBatchWrapper86_copies399 a h).2.1
  have c12770 := (publicBatchWrapper86_copies399 a h).2.2.1
  have e_190_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_15
  simp only [← c12768, ← c12769, ← c12770] at e_190_15
  have hr := e_190_15
  linear_combination hr

theorem publicBatchWrapper86_f3459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 67) = a (.wire 8 11) * a (.virt 1226) := by
  have c12771 := (publicBatchWrapper86_copies399 a h).2.2.2.1
  have c12772 := (publicBatchWrapper86_copies399 a h).2.2.2.2.1
  have c12773 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.1
  have e_190_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_16
  simp only [← c12771, ← c12772, ← c12773] at e_190_16
  have hr := e_190_16
  linear_combination hr

theorem publicBatchWrapper86_f3460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 71) = a (.wire 8 11) * a (.virt 1227) := by
  have c12774 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.1
  have c12775 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.1
  have c12776 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.1
  have e_190_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_17
  simp only [← c12774, ← c12775, ← c12776] at e_190_17
  have hr := e_190_17
  linear_combination hr

theorem publicBatchWrapper86_f3461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 75) = a (.wire 8 11) * a (.virt 1228) := by
  have c12777 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.1
  have c12778 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12779 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_190_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_18
  simp only [← c12777, ← c12778, ← c12779] at e_190_18
  have hr := e_190_18
  linear_combination hr

theorem publicBatchWrapper86_f3462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 190 79) = a (.wire 8 11) * a (.virt 1229) := by
  have c12780 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12781 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12782 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_190_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row190 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_190_19
  simp only [← c12780, ← c12781, ← c12782] at e_190_19
  have hr := e_190_19
  linear_combination hr

theorem publicBatchWrapper86_f3463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 3) = a (.wire 8 11) * a (.virt 1231) := by
  have c12783 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12784 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12785 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_191_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_0
  simp only [← c12783, ← c12784, ← c12785] at e_191_0
  have hr := e_191_0
  linear_combination hr

theorem publicBatchWrapper86_f3464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 7) = a (.wire 8 11) * a (.virt 1232) := by
  have c12786 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12787 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12788 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_191_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_1
  simp only [← c12786, ← c12787, ← c12788] at e_191_1
  have hr := e_191_1
  linear_combination hr

theorem publicBatchWrapper86_f3465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 11) = a (.wire 8 11) * a (.virt 1233) := by
  have c12789 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12790 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12791 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_191_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_2
  simp only [← c12789, ← c12790, ← c12791] at e_191_2
  have hr := e_191_2
  linear_combination hr

theorem publicBatchWrapper86_f3466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 15) = a (.wire 8 11) * a (.virt 1234) := by
  have c12792 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12793 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12794 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_191_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_3
  simp only [← c12792, ← c12793, ← c12794] at e_191_3
  have hr := e_191_3
  linear_combination hr

theorem publicBatchWrapper86_f3467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 19) = a (.wire 8 11) * a (.virt 1236) := by
  have c12795 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12796 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12797 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_191_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_4
  simp only [← c12795, ← c12796, ← c12797] at e_191_4
  have hr := e_191_4
  linear_combination hr

theorem publicBatchWrapper86_f3468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 23) = a (.wire 8 11) * a (.virt 1237) := by
  have c12798 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12799 := (publicBatchWrapper86_copies399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12800 := (publicBatchWrapper86_copies400 a h).1
  have e_191_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_5
  simp only [← c12798, ← c12799, ← c12800] at e_191_5
  have hr := e_191_5
  linear_combination hr

theorem publicBatchWrapper86_f3469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 27) = a (.wire 8 11) * a (.virt 1238) := by
  have c12801 := (publicBatchWrapper86_copies400 a h).2.1
  have c12802 := (publicBatchWrapper86_copies400 a h).2.2.1
  have c12803 := (publicBatchWrapper86_copies400 a h).2.2.2.1
  have e_191_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_6
  simp only [← c12801, ← c12802, ← c12803] at e_191_6
  have hr := e_191_6
  linear_combination hr

theorem publicBatchWrapper86_f3470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 31) = a (.wire 8 11) * a (.virt 1239) := by
  have c12804 := (publicBatchWrapper86_copies400 a h).2.2.2.2.1
  have c12805 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.1
  have c12806 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.1
  have e_191_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_7
  simp only [← c12804, ← c12805, ← c12806] at e_191_7
  have hr := e_191_7
  linear_combination hr

theorem publicBatchWrapper86_f3471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 35) = a (.wire 8 11) * a (.virt 1241) := by
  have c12807 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.1
  have c12808 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.1
  have c12809 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.1
  have e_191_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_8
  simp only [← c12807, ← c12808, ← c12809] at e_191_8
  have hr := e_191_8
  linear_combination hr

theorem publicBatchWrapper86_f3472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 39) = a (.wire 8 11) * a (.virt 1242) := by
  have c12810 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12811 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12812 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_191_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_9
  simp only [← c12810, ← c12811, ← c12812] at e_191_9
  have hr := e_191_9
  linear_combination hr

theorem publicBatchWrapper86_f3473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 43) = a (.wire 8 11) * a (.virt 1243) := by
  have c12813 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12814 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12815 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_191_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_10
  simp only [← c12813, ← c12814, ← c12815] at e_191_10
  have hr := e_191_10
  linear_combination hr

theorem publicBatchWrapper86_f3474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 47) = a (.wire 8 11) * a (.virt 1244) := by
  have c12816 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12817 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12818 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_191_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_11
  simp only [← c12816, ← c12817, ← c12818] at e_191_11
  have hr := e_191_11
  linear_combination hr

theorem publicBatchWrapper86_f3475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 51) = a (.wire 8 11) * a (.virt 1246) := by
  have c12819 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12820 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12821 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_191_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_12
  simp only [← c12819, ← c12820, ← c12821] at e_191_12
  have hr := e_191_12
  linear_combination hr

theorem publicBatchWrapper86_f3476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 55) = a (.wire 8 11) * a (.virt 1247) := by
  have c12822 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12823 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12824 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_191_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_13
  simp only [← c12822, ← c12823, ← c12824] at e_191_13
  have hr := e_191_13
  linear_combination hr

theorem publicBatchWrapper86_f3477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 59) = a (.wire 8 11) * a (.virt 1248) := by
  have c12825 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12826 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12827 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_191_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_14
  simp only [← c12825, ← c12826, ← c12827] at e_191_14
  have hr := e_191_14
  linear_combination hr

theorem publicBatchWrapper86_f3478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 63) = a (.wire 8 11) * a (.virt 1249) := by
  have c12828 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12829 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12830 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_191_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_15
  simp only [← c12828, ← c12829, ← c12830] at e_191_15
  have hr := e_191_15
  linear_combination hr

theorem publicBatchWrapper86_f3479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 67) = a (.wire 8 11) * a (.virt 1251) := by
  have c12831 := (publicBatchWrapper86_copies400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12832 := (publicBatchWrapper86_copies401 a h).1
  have c12833 := (publicBatchWrapper86_copies401 a h).2.1
  have e_191_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_16
  simp only [← c12831, ← c12832, ← c12833] at e_191_16
  have hr := e_191_16
  linear_combination hr

theorem publicBatchWrapper86_f3480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 71) = a (.wire 8 11) * a (.virt 1252) := by
  have c12834 := (publicBatchWrapper86_copies401 a h).2.2.1
  have c12835 := (publicBatchWrapper86_copies401 a h).2.2.2.1
  have c12836 := (publicBatchWrapper86_copies401 a h).2.2.2.2.1
  have e_191_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_17
  simp only [← c12834, ← c12835, ← c12836] at e_191_17
  have hr := e_191_17
  linear_combination hr

theorem publicBatchWrapper86_f3481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 75) = a (.wire 8 11) * a (.virt 1253) := by
  have c12837 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.1
  have c12838 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.1
  have c12839 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.1
  have e_191_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_18
  simp only [← c12837, ← c12838, ← c12839] at e_191_18
  have hr := e_191_18
  linear_combination hr

theorem publicBatchWrapper86_f3482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 191 79) = a (.wire 8 11) * a (.virt 1254) := by
  have c12840 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.1
  have c12841 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.1
  have c12842 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_191_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row191 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_191_19
  simp only [← c12840, ← c12841, ← c12842] at e_191_19
  have hr := e_191_19
  linear_combination hr

theorem publicBatchWrapper86_f3483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 3) = a (.wire 8 11) * a (.virt 1256) := by
  have c12843 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12844 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12845 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_192_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_0
  simp only [← c12843, ← c12844, ← c12845] at e_192_0
  have hr := e_192_0
  linear_combination hr

theorem publicBatchWrapper86_f3484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 7) = a (.wire 8 11) * a (.virt 1257) := by
  have c12846 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12847 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12848 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_192_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_1
  simp only [← c12846, ← c12847, ← c12848] at e_192_1
  have hr := e_192_1
  linear_combination hr

theorem publicBatchWrapper86_f3485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 11) = a (.wire 8 11) * a (.virt 1258) := by
  have c12849 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12850 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12851 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_192_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_2
  simp only [← c12849, ← c12850, ← c12851] at e_192_2
  have hr := e_192_2
  linear_combination hr

theorem publicBatchWrapper86_f3486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 15) = a (.wire 8 11) * a (.virt 1259) := by
  have c12852 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12853 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12854 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_192_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_3
  simp only [← c12852, ← c12853, ← c12854] at e_192_3
  have hr := e_192_3
  linear_combination hr

theorem publicBatchWrapper86_f3487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 19) = a (.wire 8 11) * a (.virt 1261) := by
  have c12855 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12856 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12857 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_192_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_4
  simp only [← c12855, ← c12856, ← c12857] at e_192_4
  have hr := e_192_4
  linear_combination hr

theorem publicBatchWrapper86_f3488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 23) = a (.wire 8 11) * a (.virt 1262) := by
  have c12858 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12859 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12860 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_192_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_5
  simp only [← c12858, ← c12859, ← c12860] at e_192_5
  have hr := e_192_5
  linear_combination hr

theorem publicBatchWrapper86_f3489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 27) = a (.wire 8 11) * a (.virt 1263) := by
  have c12861 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12862 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12863 := (publicBatchWrapper86_copies401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_192_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_6
  simp only [← c12861, ← c12862, ← c12863] at e_192_6
  have hr := e_192_6
  linear_combination hr

theorem publicBatchWrapper86_f3490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 31) = a (.wire 8 11) * a (.virt 1264) := by
  have c12864 := (publicBatchWrapper86_copies402 a h).1
  have c12865 := (publicBatchWrapper86_copies402 a h).2.1
  have c12866 := (publicBatchWrapper86_copies402 a h).2.2.1
  have e_192_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_7
  simp only [← c12864, ← c12865, ← c12866] at e_192_7
  have hr := e_192_7
  linear_combination hr

theorem publicBatchWrapper86_f3491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 35) = a (.wire 8 11) * a (.virt 1266) := by
  have c12867 := (publicBatchWrapper86_copies402 a h).2.2.2.1
  have c12868 := (publicBatchWrapper86_copies402 a h).2.2.2.2.1
  have c12869 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.1
  have e_192_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_8
  simp only [← c12867, ← c12868, ← c12869] at e_192_8
  have hr := e_192_8
  linear_combination hr

theorem publicBatchWrapper86_f3492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 39) = a (.wire 8 11) * a (.virt 1267) := by
  have c12870 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.1
  have c12871 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.1
  have c12872 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.1
  have e_192_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_9
  simp only [← c12870, ← c12871, ← c12872] at e_192_9
  have hr := e_192_9
  linear_combination hr

theorem publicBatchWrapper86_f3493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 43) = a (.wire 8 11) * a (.virt 1268) := by
  have c12873 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.1
  have c12874 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12875 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_192_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_10
  simp only [← c12873, ← c12874, ← c12875] at e_192_10
  have hr := e_192_10
  linear_combination hr

theorem publicBatchWrapper86_f3494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 47) = a (.wire 8 11) * a (.virt 1269) := by
  have c12876 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12877 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12878 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_192_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_11
  simp only [← c12876, ← c12877, ← c12878] at e_192_11
  have hr := e_192_11
  linear_combination hr

theorem publicBatchWrapper86_f3495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 51) = a (.wire 8 11) * a (.virt 1271) := by
  have c12879 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12880 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12881 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_192_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_12
  simp only [← c12879, ← c12880, ← c12881] at e_192_12
  have hr := e_192_12
  linear_combination hr

theorem publicBatchWrapper86_f3496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 55) = a (.wire 8 11) * a (.virt 1272) := by
  have c12882 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12883 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12884 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_192_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_13
  simp only [← c12882, ← c12883, ← c12884] at e_192_13
  have hr := e_192_13
  linear_combination hr

theorem publicBatchWrapper86_f3497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 59) = a (.wire 8 11) * a (.virt 1273) := by
  have c12885 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12886 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12887 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_192_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_14
  simp only [← c12885, ← c12886, ← c12887] at e_192_14
  have hr := e_192_14
  linear_combination hr

theorem publicBatchWrapper86_f3498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 63) = a (.wire 8 11) * a (.virt 1274) := by
  have c12888 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12889 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12890 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_192_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_15
  simp only [← c12888, ← c12889, ← c12890] at e_192_15
  have hr := e_192_15
  linear_combination hr

theorem publicBatchWrapper86_f3499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 67) = a (.wire 8 11) * a (.virt 1276) := by
  have c12891 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12892 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12893 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_192_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_16
  simp only [← c12891, ← c12892, ← c12893] at e_192_16
  have hr := e_192_16
  linear_combination hr

theorem publicBatchWrapper86_f3500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 71) = a (.wire 8 11) * a (.virt 1277) := by
  have c12894 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12895 := (publicBatchWrapper86_copies402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12896 := (publicBatchWrapper86_copies403 a h).1
  have e_192_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_17
  simp only [← c12894, ← c12895, ← c12896] at e_192_17
  have hr := e_192_17
  linear_combination hr

theorem publicBatchWrapper86_f3501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 75) = a (.wire 8 11) * a (.virt 1278) := by
  have c12897 := (publicBatchWrapper86_copies403 a h).2.1
  have c12898 := (publicBatchWrapper86_copies403 a h).2.2.1
  have c12899 := (publicBatchWrapper86_copies403 a h).2.2.2.1
  have e_192_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_18
  simp only [← c12897, ← c12898, ← c12899] at e_192_18
  have hr := e_192_18
  linear_combination hr

theorem publicBatchWrapper86_f3502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 192 79) = a (.wire 8 11) * a (.virt 1279) := by
  have c12900 := (publicBatchWrapper86_copies403 a h).2.2.2.2.1
  have c12901 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.1
  have c12902 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.1
  have e_192_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row192 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_192_19
  simp only [← c12900, ← c12901, ← c12902] at e_192_19
  have hr := e_192_19
  linear_combination hr

theorem publicBatchWrapper86_f3503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 3) = a (.wire 8 11) * a (.virt 1281) := by
  have c12903 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.1
  have c12904 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.1
  have c12905 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.1
  have e_193_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_0
  simp only [← c12903, ← c12904, ← c12905] at e_193_0
  have hr := e_193_0
  linear_combination hr

theorem publicBatchWrapper86_f3504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 7) = a (.wire 8 11) * a (.virt 1282) := by
  have c12906 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12907 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12908 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_193_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_1
  simp only [← c12906, ← c12907, ← c12908] at e_193_1
  have hr := e_193_1
  linear_combination hr

theorem publicBatchWrapper86_f3505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 11) = a (.wire 8 11) * a (.virt 1283) := by
  have c12909 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12910 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12911 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_193_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_2
  simp only [← c12909, ← c12910, ← c12911] at e_193_2
  have hr := e_193_2
  linear_combination hr

theorem publicBatchWrapper86_f3506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 15) = a (.wire 8 11) * a (.virt 1284) := by
  have c12912 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12913 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12914 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_193_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_3
  simp only [← c12912, ← c12913, ← c12914] at e_193_3
  have hr := e_193_3
  linear_combination hr

theorem publicBatchWrapper86_f3507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 19) = a (.wire 8 11) * a (.virt 1286) := by
  have c12915 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12916 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12917 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_193_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_4
  simp only [← c12915, ← c12916, ← c12917] at e_193_4
  have hr := e_193_4
  linear_combination hr

theorem publicBatchWrapper86_f3508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 23) = a (.wire 8 11) * a (.virt 1287) := by
  have c12918 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12919 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12920 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_193_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_5
  simp only [← c12918, ← c12919, ← c12920] at e_193_5
  have hr := e_193_5
  linear_combination hr

theorem publicBatchWrapper86_f3509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 27) = a (.wire 8 11) * a (.virt 1288) := by
  have c12921 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12922 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12923 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_193_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_6
  simp only [← c12921, ← c12922, ← c12923] at e_193_6
  have hr := e_193_6
  linear_combination hr

theorem publicBatchWrapper86_f3510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 31) = a (.wire 8 11) * a (.virt 1289) := by
  have c12924 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12925 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12926 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_193_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_7
  simp only [← c12924, ← c12925, ← c12926] at e_193_7
  have hr := e_193_7
  linear_combination hr

theorem publicBatchWrapper86_f3511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 35) = a (.wire 8 11) * a (.virt 1291) := by
  have c12927 := (publicBatchWrapper86_copies403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12928 := (publicBatchWrapper86_copies404 a h).1
  have c12929 := (publicBatchWrapper86_copies404 a h).2.1
  have e_193_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_8
  simp only [← c12927, ← c12928, ← c12929] at e_193_8
  have hr := e_193_8
  linear_combination hr

theorem publicBatchWrapper86_f3512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 39) = a (.wire 8 11) * a (.virt 1292) := by
  have c12930 := (publicBatchWrapper86_copies404 a h).2.2.1
  have c12931 := (publicBatchWrapper86_copies404 a h).2.2.2.1
  have c12932 := (publicBatchWrapper86_copies404 a h).2.2.2.2.1
  have e_193_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_9
  simp only [← c12930, ← c12931, ← c12932] at e_193_9
  have hr := e_193_9
  linear_combination hr

theorem publicBatchWrapper86_f3513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 43) = a (.wire 8 11) * a (.virt 1293) := by
  have c12933 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.1
  have c12934 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.1
  have c12935 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.1
  have e_193_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_10
  simp only [← c12933, ← c12934, ← c12935] at e_193_10
  have hr := e_193_10
  linear_combination hr

theorem publicBatchWrapper86_f3514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 47) = a (.wire 8 11) * a (.virt 1294) := by
  have c12936 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.1
  have c12937 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.1
  have c12938 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_193_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_11
  simp only [← c12936, ← c12937, ← c12938] at e_193_11
  have hr := e_193_11
  linear_combination hr

theorem publicBatchWrapper86_f3515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 51) = a (.wire 8 11) * a (.virt 1296) := by
  have c12939 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12940 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12941 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_193_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_12
  simp only [← c12939, ← c12940, ← c12941] at e_193_12
  have hr := e_193_12
  linear_combination hr

theorem publicBatchWrapper86_f3516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 55) = a (.wire 8 11) * a (.virt 1297) := by
  have c12942 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12943 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12944 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_193_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_13
  simp only [← c12942, ← c12943, ← c12944] at e_193_13
  have hr := e_193_13
  linear_combination hr

theorem publicBatchWrapper86_f3517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 59) = a (.wire 8 11) * a (.virt 1298) := by
  have c12945 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12946 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12947 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_193_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_14
  simp only [← c12945, ← c12946, ← c12947] at e_193_14
  have hr := e_193_14
  linear_combination hr

theorem publicBatchWrapper86_f3518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 63) = a (.wire 8 11) * a (.virt 1299) := by
  have c12948 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12949 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12950 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_193_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_15
  simp only [← c12948, ← c12949, ← c12950] at e_193_15
  have hr := e_193_15
  linear_combination hr

theorem publicBatchWrapper86_f3519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 67) = a (.wire 8 11) * a (.virt 1301) := by
  have c12951 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12952 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12953 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_193_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_16
  simp only [← c12951, ← c12952, ← c12953] at e_193_16
  have hr := e_193_16
  linear_combination hr

theorem publicBatchWrapper86_f3520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 71) = a (.wire 8 11) * a (.virt 1302) := by
  have c12954 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12955 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12956 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_193_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_17
  simp only [← c12954, ← c12955, ← c12956] at e_193_17
  have hr := e_193_17
  linear_combination hr

theorem publicBatchWrapper86_f3521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 75) = a (.wire 8 11) * a (.virt 1303) := by
  have c12957 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12958 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12959 := (publicBatchWrapper86_copies404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_193_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_18
  simp only [← c12957, ← c12958, ← c12959] at e_193_18
  have hr := e_193_18
  linear_combination hr

theorem publicBatchWrapper86_f3522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 193 79) = a (.wire 8 11) * a (.virt 1304) := by
  have c12960 := (publicBatchWrapper86_copies405 a h).1
  have c12961 := (publicBatchWrapper86_copies405 a h).2.1
  have c12962 := (publicBatchWrapper86_copies405 a h).2.2.1
  have e_193_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row193 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_193_19
  simp only [← c12960, ← c12961, ← c12962] at e_193_19
  have hr := e_193_19
  linear_combination hr

theorem publicBatchWrapper86_f3523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 3) = a (.wire 8 11) * a (.virt 1306) := by
  have c12963 := (publicBatchWrapper86_copies405 a h).2.2.2.1
  have c12964 := (publicBatchWrapper86_copies405 a h).2.2.2.2.1
  have c12965 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.1
  have e_194_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_0
  simp only [← c12963, ← c12964, ← c12965] at e_194_0
  have hr := e_194_0
  linear_combination hr

theorem publicBatchWrapper86_f3524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 7) = a (.wire 8 11) * a (.virt 1307) := by
  have c12966 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.1
  have c12967 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.1
  have c12968 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.1
  have e_194_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_1
  simp only [← c12966, ← c12967, ← c12968] at e_194_1
  have hr := e_194_1
  linear_combination hr

theorem publicBatchWrapper86_f3525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 11) = a (.wire 8 11) * a (.virt 1308) := by
  have c12969 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.1
  have c12970 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.1
  have c12971 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_194_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_2
  simp only [← c12969, ← c12970, ← c12971] at e_194_2
  have hr := e_194_2
  linear_combination hr

theorem publicBatchWrapper86_f3526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 15) = a (.wire 8 11) * a (.virt 1309) := by
  have c12972 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12973 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12974 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_194_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_3
  simp only [← c12972, ← c12973, ← c12974] at e_194_3
  have hr := e_194_3
  linear_combination hr

theorem publicBatchWrapper86_f3527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 19) = a (.wire 8 11) * a (.virt 1311) := by
  have c12975 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12976 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12977 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_194_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_4
  simp only [← c12975, ← c12976, ← c12977] at e_194_4
  have hr := e_194_4
  linear_combination hr

theorem publicBatchWrapper86_f3528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 23) = a (.wire 8 11) * a (.virt 1312) := by
  have c12978 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12979 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12980 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_194_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_5
  simp only [← c12978, ← c12979, ← c12980] at e_194_5
  have hr := e_194_5
  linear_combination hr

theorem publicBatchWrapper86_f3529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 27) = a (.wire 8 11) * a (.virt 1313) := by
  have c12981 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12982 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12983 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_194_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_6
  simp only [← c12981, ← c12982, ← c12983] at e_194_6
  have hr := e_194_6
  linear_combination hr

theorem publicBatchWrapper86_f3530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 31) = a (.wire 8 11) * a (.virt 1314) := by
  have c12984 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12985 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12986 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_194_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_7
  simp only [← c12984, ← c12985, ← c12986] at e_194_7
  have hr := e_194_7
  linear_combination hr

theorem publicBatchWrapper86_f3531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 35) = a (.wire 8 11) * a (.virt 1316) := by
  have c12987 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12988 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12989 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_194_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_8
  simp only [← c12987, ← c12988, ← c12989] at e_194_8
  have hr := e_194_8
  linear_combination hr

theorem publicBatchWrapper86_f3532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 39) = a (.wire 8 11) * a (.virt 1317) := by
  have c12990 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c12991 := (publicBatchWrapper86_copies405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c12992 := (publicBatchWrapper86_copies406 a h).1
  have e_194_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_9
  simp only [← c12990, ← c12991, ← c12992] at e_194_9
  have hr := e_194_9
  linear_combination hr

theorem publicBatchWrapper86_f3533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 43) = a (.wire 8 11) * a (.virt 1318) := by
  have c12993 := (publicBatchWrapper86_copies406 a h).2.1
  have c12994 := (publicBatchWrapper86_copies406 a h).2.2.1
  have c12995 := (publicBatchWrapper86_copies406 a h).2.2.2.1
  have e_194_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_10
  simp only [← c12993, ← c12994, ← c12995] at e_194_10
  have hr := e_194_10
  linear_combination hr

theorem publicBatchWrapper86_f3534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 47) = a (.wire 8 11) * a (.virt 1319) := by
  have c12996 := (publicBatchWrapper86_copies406 a h).2.2.2.2.1
  have c12997 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.1
  have c12998 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.1
  have e_194_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_11
  simp only [← c12996, ← c12997, ← c12998] at e_194_11
  have hr := e_194_11
  linear_combination hr

theorem publicBatchWrapper86_f3535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 51) = a (.wire 8 11) * a (.virt 1321) := by
  have c12999 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.1
  have c13000 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.1
  have c13001 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.1
  have e_194_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_12
  simp only [← c12999, ← c13000, ← c13001] at e_194_12
  have hr := e_194_12
  linear_combination hr

theorem publicBatchWrapper86_f3536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 55) = a (.wire 8 11) * a (.virt 1322) := by
  have c13002 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13003 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13004 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_194_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_13
  simp only [← c13002, ← c13003, ← c13004] at e_194_13
  have hr := e_194_13
  linear_combination hr

theorem publicBatchWrapper86_f3537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 59) = a (.wire 8 11) * a (.virt 1323) := by
  have c13005 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13006 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13007 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_194_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_14
  simp only [← c13005, ← c13006, ← c13007] at e_194_14
  have hr := e_194_14
  linear_combination hr

theorem publicBatchWrapper86_f3538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 63) = a (.wire 8 11) * a (.virt 1324) := by
  have c13008 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13009 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13010 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_194_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_15
  simp only [← c13008, ← c13009, ← c13010] at e_194_15
  have hr := e_194_15
  linear_combination hr

theorem publicBatchWrapper86_f3539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 67) = a (.wire 8 11) * a (.virt 1326) := by
  have c13011 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13012 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13013 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_194_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_16
  simp only [← c13011, ← c13012, ← c13013] at e_194_16
  have hr := e_194_16
  linear_combination hr

theorem publicBatchWrapper86_f3540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 71) = a (.wire 8 11) * a (.virt 1327) := by
  have c13014 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13015 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13016 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_194_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_17
  simp only [← c13014, ← c13015, ← c13016] at e_194_17
  have hr := e_194_17
  linear_combination hr

theorem publicBatchWrapper86_f3541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 75) = a (.wire 8 11) * a (.virt 1328) := by
  have c13017 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13018 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13019 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_194_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_18
  simp only [← c13017, ← c13018, ← c13019] at e_194_18
  have hr := e_194_18
  linear_combination hr

theorem publicBatchWrapper86_f3542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 194 79) = a (.wire 8 11) * a (.virt 1329) := by
  have c13020 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13021 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13022 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_194_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row194 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_194_19
  simp only [← c13020, ← c13021, ← c13022] at e_194_19
  have hr := e_194_19
  linear_combination hr

theorem publicBatchWrapper86_f3543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 3) = a (.wire 8 11) * a (.virt 1331) := by
  have c13023 := (publicBatchWrapper86_copies406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13024 := (publicBatchWrapper86_copies407 a h).1
  have c13025 := (publicBatchWrapper86_copies407 a h).2.1
  have e_195_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_0
  simp only [← c13023, ← c13024, ← c13025] at e_195_0
  have hr := e_195_0
  linear_combination hr

theorem publicBatchWrapper86_f3544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 7) = a (.wire 8 11) * a (.virt 1332) := by
  have c13026 := (publicBatchWrapper86_copies407 a h).2.2.1
  have c13027 := (publicBatchWrapper86_copies407 a h).2.2.2.1
  have c13028 := (publicBatchWrapper86_copies407 a h).2.2.2.2.1
  have e_195_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_1
  simp only [← c13026, ← c13027, ← c13028] at e_195_1
  have hr := e_195_1
  linear_combination hr

theorem publicBatchWrapper86_f3545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 11) = a (.wire 8 11) * a (.virt 1333) := by
  have c13029 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.1
  have c13030 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.1
  have c13031 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.1
  have e_195_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_2
  simp only [← c13029, ← c13030, ← c13031] at e_195_2
  have hr := e_195_2
  linear_combination hr

theorem publicBatchWrapper86_f3546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 15) = a (.wire 8 11) * a (.virt 1334) := by
  have c13032 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.1
  have c13033 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.1
  have c13034 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_195_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_3
  simp only [← c13032, ← c13033, ← c13034] at e_195_3
  have hr := e_195_3
  linear_combination hr

theorem publicBatchWrapper86_f3547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 19) = a (.wire 8 11) * a (.virt 1336) := by
  have c13035 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13036 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13037 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_195_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_4
  simp only [← c13035, ← c13036, ← c13037] at e_195_4
  have hr := e_195_4
  linear_combination hr

theorem publicBatchWrapper86_f3548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 23) = a (.wire 8 11) * a (.virt 1337) := by
  have c13038 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13039 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13040 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_195_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_5
  simp only [← c13038, ← c13039, ← c13040] at e_195_5
  have hr := e_195_5
  linear_combination hr

theorem publicBatchWrapper86_f3549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 27) = a (.wire 8 11) * a (.virt 1338) := by
  have c13041 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13042 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13043 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_195_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_6
  simp only [← c13041, ← c13042, ← c13043] at e_195_6
  have hr := e_195_6
  linear_combination hr

theorem publicBatchWrapper86_f3550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 31) = a (.wire 8 11) * a (.virt 1339) := by
  have c13044 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13045 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13046 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_195_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_7
  simp only [← c13044, ← c13045, ← c13046] at e_195_7
  have hr := e_195_7
  linear_combination hr

theorem publicBatchWrapper86_f3551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 35) = a (.wire 8 11) * a (.virt 1341) := by
  have c13047 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13048 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13049 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_195_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_8
  simp only [← c13047, ← c13048, ← c13049] at e_195_8
  have hr := e_195_8
  linear_combination hr

theorem publicBatchWrapper86_f3552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 39) = a (.wire 8 11) * a (.virt 1342) := by
  have c13050 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13051 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13052 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_195_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_9
  simp only [← c13050, ← c13051, ← c13052] at e_195_9
  have hr := e_195_9
  linear_combination hr

theorem publicBatchWrapper86_f3553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 43) = a (.wire 8 11) * a (.virt 1343) := by
  have c13053 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13054 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13055 := (publicBatchWrapper86_copies407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_195_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_10
  simp only [← c13053, ← c13054, ← c13055] at e_195_10
  have hr := e_195_10
  linear_combination hr

theorem publicBatchWrapper86_f3554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 47) = a (.wire 8 11) * a (.virt 1344) := by
  have c13056 := (publicBatchWrapper86_copies408 a h).1
  have c13057 := (publicBatchWrapper86_copies408 a h).2.1
  have c13058 := (publicBatchWrapper86_copies408 a h).2.2.1
  have e_195_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_11
  simp only [← c13056, ← c13057, ← c13058] at e_195_11
  have hr := e_195_11
  linear_combination hr

theorem publicBatchWrapper86_f3555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 51) = a (.wire 8 11) * a (.virt 1346) := by
  have c13059 := (publicBatchWrapper86_copies408 a h).2.2.2.1
  have c13060 := (publicBatchWrapper86_copies408 a h).2.2.2.2.1
  have c13061 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.1
  have e_195_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_12
  simp only [← c13059, ← c13060, ← c13061] at e_195_12
  have hr := e_195_12
  linear_combination hr

theorem publicBatchWrapper86_f3556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 55) = a (.wire 8 11) * a (.virt 1347) := by
  have c13062 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.1
  have c13063 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.1
  have c13064 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.1
  have e_195_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_13
  simp only [← c13062, ← c13063, ← c13064] at e_195_13
  have hr := e_195_13
  linear_combination hr

theorem publicBatchWrapper86_f3557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 59) = a (.wire 8 11) * a (.virt 1348) := by
  have c13065 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.1
  have c13066 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13067 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_195_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_14
  simp only [← c13065, ← c13066, ← c13067] at e_195_14
  have hr := e_195_14
  linear_combination hr

theorem publicBatchWrapper86_f3558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 63) = a (.wire 8 11) * a (.virt 1349) := by
  have c13068 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13069 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13070 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_195_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_15
  simp only [← c13068, ← c13069, ← c13070] at e_195_15
  have hr := e_195_15
  linear_combination hr

theorem publicBatchWrapper86_f3559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 67) = a (.wire 8 11) * a (.virt 1351) := by
  have c13071 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13072 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13073 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_195_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_16
  simp only [← c13071, ← c13072, ← c13073] at e_195_16
  have hr := e_195_16
  linear_combination hr

theorem publicBatchWrapper86_f3560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 71) = a (.wire 8 11) * a (.virt 1352) := by
  have c13074 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13075 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13076 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_195_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_17
  simp only [← c13074, ← c13075, ← c13076] at e_195_17
  have hr := e_195_17
  linear_combination hr

theorem publicBatchWrapper86_f3561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 75) = a (.wire 8 11) * a (.virt 1353) := by
  have c13077 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13078 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13079 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_195_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_18
  simp only [← c13077, ← c13078, ← c13079] at e_195_18
  have hr := e_195_18
  linear_combination hr

theorem publicBatchWrapper86_f3562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 195 79) = a (.wire 8 11) * a (.virt 1354) := by
  have c13080 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13081 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13082 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_195_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row195 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_195_19
  simp only [← c13080, ← c13081, ← c13082] at e_195_19
  have hr := e_195_19
  linear_combination hr

theorem publicBatchWrapper86_f3563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 3) = a (.wire 8 11) * a (.virt 1356) := by
  have c13083 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13084 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13085 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_196_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_0
  simp only [← c13083, ← c13084, ← c13085] at e_196_0
  have hr := e_196_0
  linear_combination hr

theorem publicBatchWrapper86_f3564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 7) = a (.wire 8 11) * a (.virt 1357) := by
  have c13086 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13087 := (publicBatchWrapper86_copies408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13088 := (publicBatchWrapper86_copies409 a h).1
  have e_196_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_1
  simp only [← c13086, ← c13087, ← c13088] at e_196_1
  have hr := e_196_1
  linear_combination hr

theorem publicBatchWrapper86_f3565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 11) = a (.wire 8 11) * a (.virt 1358) := by
  have c13089 := (publicBatchWrapper86_copies409 a h).2.1
  have c13090 := (publicBatchWrapper86_copies409 a h).2.2.1
  have c13091 := (publicBatchWrapper86_copies409 a h).2.2.2.1
  have e_196_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_2
  simp only [← c13089, ← c13090, ← c13091] at e_196_2
  have hr := e_196_2
  linear_combination hr

theorem publicBatchWrapper86_f3566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 15) = a (.wire 8 11) * a (.virt 1359) := by
  have c13092 := (publicBatchWrapper86_copies409 a h).2.2.2.2.1
  have c13093 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.1
  have c13094 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.1
  have e_196_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_3
  simp only [← c13092, ← c13093, ← c13094] at e_196_3
  have hr := e_196_3
  linear_combination hr

theorem publicBatchWrapper86_f3567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 19) = a (.wire 8 11) * a (.virt 1361) := by
  have c13095 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.1
  have c13096 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.1
  have c13097 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.1
  have e_196_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_4
  simp only [← c13095, ← c13096, ← c13097] at e_196_4
  have hr := e_196_4
  linear_combination hr

theorem publicBatchWrapper86_f3568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 23) = a (.wire 8 11) * a (.virt 1362) := by
  have c13098 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13099 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13100 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_196_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_5
  simp only [← c13098, ← c13099, ← c13100] at e_196_5
  have hr := e_196_5
  linear_combination hr

theorem publicBatchWrapper86_f3569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 27) = a (.wire 8 11) * a (.virt 1363) := by
  have c13101 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13102 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13103 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_196_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_6
  simp only [← c13101, ← c13102, ← c13103] at e_196_6
  have hr := e_196_6
  linear_combination hr

theorem publicBatchWrapper86_f3570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 31) = a (.wire 8 11) * a (.virt 1364) := by
  have c13104 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13105 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13106 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_196_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_7
  simp only [← c13104, ← c13105, ← c13106] at e_196_7
  have hr := e_196_7
  linear_combination hr

theorem publicBatchWrapper86_f3571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 35) = a (.wire 8 11) * a (.virt 1366) := by
  have c13107 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13108 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13109 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_196_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_8
  simp only [← c13107, ← c13108, ← c13109] at e_196_8
  have hr := e_196_8
  linear_combination hr

theorem publicBatchWrapper86_f3572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 39) = a (.wire 8 11) * a (.virt 1367) := by
  have c13110 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13111 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13112 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_196_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_9
  simp only [← c13110, ← c13111, ← c13112] at e_196_9
  have hr := e_196_9
  linear_combination hr

theorem publicBatchWrapper86_f3573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 43) = a (.wire 8 11) * a (.virt 1368) := by
  have c13113 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13114 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13115 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_196_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_10
  simp only [← c13113, ← c13114, ← c13115] at e_196_10
  have hr := e_196_10
  linear_combination hr

theorem publicBatchWrapper86_f3574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 47) = a (.wire 8 11) * a (.virt 1369) := by
  have c13116 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13117 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13118 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_196_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_11
  simp only [← c13116, ← c13117, ← c13118] at e_196_11
  have hr := e_196_11
  linear_combination hr

theorem publicBatchWrapper86_f3575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 51) = a (.wire 8 47) * a (.virt 1411) := by
  have c13119 := (publicBatchWrapper86_copies409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13120 := (publicBatchWrapper86_copies410 a h).1
  have c13121 := (publicBatchWrapper86_copies410 a h).2.1
  have e_196_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_12
  simp only [← c13119, ← c13120, ← c13121] at e_196_12
  have hr := e_196_12
  linear_combination hr

theorem publicBatchWrapper86_f3576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 55) = a (.wire 8 47) * a (.virt 1412) := by
  have c13122 := (publicBatchWrapper86_copies410 a h).2.2.1
  have c13123 := (publicBatchWrapper86_copies410 a h).2.2.2.1
  have c13124 := (publicBatchWrapper86_copies410 a h).2.2.2.2.1
  have e_196_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_13
  simp only [← c13122, ← c13123, ← c13124] at e_196_13
  have hr := e_196_13
  linear_combination hr

theorem publicBatchWrapper86_f3577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 59) = a (.wire 8 47) * a (.virt 1413) := by
  have c13125 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.1
  have c13126 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.1
  have c13127 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.1
  have e_196_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_14
  simp only [← c13125, ← c13126, ← c13127] at e_196_14
  have hr := e_196_14
  linear_combination hr

theorem publicBatchWrapper86_f3578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 63) = a (.wire 8 47) * a (.virt 1414) := by
  have c13128 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.1
  have c13129 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.1
  have c13130 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_196_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_15
  simp only [← c13128, ← c13129, ← c13130] at e_196_15
  have hr := e_196_15
  linear_combination hr

theorem publicBatchWrapper86_f3579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 67) = a (.wire 8 47) * a (.virt 1416) := by
  have c13131 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13132 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13133 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_196_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_16
  simp only [← c13131, ← c13132, ← c13133] at e_196_16
  have hr := e_196_16
  linear_combination hr

theorem publicBatchWrapper86_f3580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 71) = a (.wire 8 47) * a (.virt 1417) := by
  have c13134 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13135 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13136 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_196_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_17
  simp only [← c13134, ← c13135, ← c13136] at e_196_17
  have hr := e_196_17
  linear_combination hr

theorem publicBatchWrapper86_f3581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 75) = a (.wire 8 47) * a (.virt 1418) := by
  have c13137 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13138 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13139 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_196_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_18
  simp only [← c13137, ← c13138, ← c13139] at e_196_18
  have hr := e_196_18
  linear_combination hr

theorem publicBatchWrapper86_f3582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 196 79) = a (.wire 8 47) * a (.virt 1419) := by
  have c13140 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13141 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13142 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_196_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row196 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_196_19
  simp only [← c13140, ← c13141, ← c13142] at e_196_19
  have hr := e_196_19
  linear_combination hr

theorem publicBatchWrapper86_f3583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 3) = a (.wire 8 47) * a (.virt 1421) := by
  have c13143 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13144 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13145 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_197_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_0
  simp only [← c13143, ← c13144, ← c13145] at e_197_0
  have hr := e_197_0
  linear_combination hr

theorem publicBatchWrapper86_f3584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 7) = a (.wire 8 47) * a (.virt 1422) := by
  have c13146 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13147 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13148 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_197_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_1
  simp only [← c13146, ← c13147, ← c13148] at e_197_1
  have hr := e_197_1
  linear_combination hr

theorem publicBatchWrapper86_f3585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 11) = a (.wire 8 47) * a (.virt 1423) := by
  have c13149 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13150 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13151 := (publicBatchWrapper86_copies410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_197_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_2
  simp only [← c13149, ← c13150, ← c13151] at e_197_2
  have hr := e_197_2
  linear_combination hr

theorem publicBatchWrapper86_f3586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 15) = a (.wire 8 47) * a (.virt 1424) := by
  have c13152 := (publicBatchWrapper86_copies411 a h).1
  have c13153 := (publicBatchWrapper86_copies411 a h).2.1
  have c13154 := (publicBatchWrapper86_copies411 a h).2.2.1
  have e_197_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_3
  simp only [← c13152, ← c13153, ← c13154] at e_197_3
  have hr := e_197_3
  linear_combination hr

theorem publicBatchWrapper86_f3587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 19) = a (.wire 8 47) * a (.virt 1426) := by
  have c13155 := (publicBatchWrapper86_copies411 a h).2.2.2.1
  have c13156 := (publicBatchWrapper86_copies411 a h).2.2.2.2.1
  have c13157 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.1
  have e_197_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_4
  simp only [← c13155, ← c13156, ← c13157] at e_197_4
  have hr := e_197_4
  linear_combination hr

theorem publicBatchWrapper86_f3588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 23) = a (.wire 8 47) * a (.virt 1427) := by
  have c13158 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.1
  have c13159 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.1
  have c13160 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.1
  have e_197_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_5
  simp only [← c13158, ← c13159, ← c13160] at e_197_5
  have hr := e_197_5
  linear_combination hr

theorem publicBatchWrapper86_f3589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 27) = a (.wire 8 47) * a (.virt 1428) := by
  have c13161 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.1
  have c13162 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13163 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_197_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_6
  simp only [← c13161, ← c13162, ← c13163] at e_197_6
  have hr := e_197_6
  linear_combination hr

theorem publicBatchWrapper86_f3590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 31) = a (.wire 8 47) * a (.virt 1429) := by
  have c13164 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13165 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13166 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_197_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_7
  simp only [← c13164, ← c13165, ← c13166] at e_197_7
  have hr := e_197_7
  linear_combination hr

theorem publicBatchWrapper86_f3591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 35) = a (.wire 8 47) * a (.virt 1431) := by
  have c13167 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13168 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13169 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_197_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_8
  simp only [← c13167, ← c13168, ← c13169] at e_197_8
  have hr := e_197_8
  linear_combination hr

theorem publicBatchWrapper86_f3592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 39) = a (.wire 8 47) * a (.virt 1432) := by
  have c13170 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13171 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13172 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_197_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_9
  simp only [← c13170, ← c13171, ← c13172] at e_197_9
  have hr := e_197_9
  linear_combination hr

theorem publicBatchWrapper86_f3593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 43) = a (.wire 8 47) * a (.virt 1433) := by
  have c13173 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13174 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13175 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_197_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_10
  simp only [← c13173, ← c13174, ← c13175] at e_197_10
  have hr := e_197_10
  linear_combination hr

theorem publicBatchWrapper86_f3594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 47) = a (.wire 8 47) * a (.virt 1434) := by
  have c13176 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13177 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13178 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_197_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_11
  simp only [← c13176, ← c13177, ← c13178] at e_197_11
  have hr := e_197_11
  linear_combination hr

theorem publicBatchWrapper86_f3595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 51) = a (.wire 8 47) * a (.virt 1436) := by
  have c13179 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13180 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13181 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_197_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_12
  simp only [← c13179, ← c13180, ← c13181] at e_197_12
  have hr := e_197_12
  linear_combination hr

theorem publicBatchWrapper86_f3596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 55) = a (.wire 8 47) * a (.virt 1437) := by
  have c13182 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13183 := (publicBatchWrapper86_copies411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13184 := (publicBatchWrapper86_copies412 a h).1
  have e_197_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_13
  simp only [← c13182, ← c13183, ← c13184] at e_197_13
  have hr := e_197_13
  linear_combination hr

theorem publicBatchWrapper86_f3597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 59) = a (.wire 8 47) * a (.virt 1438) := by
  have c13185 := (publicBatchWrapper86_copies412 a h).2.1
  have c13186 := (publicBatchWrapper86_copies412 a h).2.2.1
  have c13187 := (publicBatchWrapper86_copies412 a h).2.2.2.1
  have e_197_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_14
  simp only [← c13185, ← c13186, ← c13187] at e_197_14
  have hr := e_197_14
  linear_combination hr

theorem publicBatchWrapper86_f3598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 63) = a (.wire 8 47) * a (.virt 1439) := by
  have c13188 := (publicBatchWrapper86_copies412 a h).2.2.2.2.1
  have c13189 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.1
  have c13190 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.1
  have e_197_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_15
  simp only [← c13188, ← c13189, ← c13190] at e_197_15
  have hr := e_197_15
  linear_combination hr

theorem publicBatchWrapper86_f3599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 67) = a (.wire 8 47) * a (.virt 1441) := by
  have c13191 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.1
  have c13192 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.1
  have c13193 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.1
  have e_197_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_16
  simp only [← c13191, ← c13192, ← c13193] at e_197_16
  have hr := e_197_16
  linear_combination hr

theorem publicBatchWrapper86_f3600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 71) = a (.wire 8 47) * a (.virt 1442) := by
  have c13194 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13195 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13196 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_197_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_17
  simp only [← c13194, ← c13195, ← c13196] at e_197_17
  have hr := e_197_17
  linear_combination hr

theorem publicBatchWrapper86_f3601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 75) = a (.wire 8 47) * a (.virt 1443) := by
  have c13197 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13198 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13199 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_197_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_18
  simp only [← c13197, ← c13198, ← c13199] at e_197_18
  have hr := e_197_18
  linear_combination hr

theorem publicBatchWrapper86_f3602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 197 79) = a (.wire 8 47) * a (.virt 1444) := by
  have c13200 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13201 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13202 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_197_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row197 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_197_19
  simp only [← c13200, ← c13201, ← c13202] at e_197_19
  have hr := e_197_19
  linear_combination hr

theorem publicBatchWrapper86_f3603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 3) = a (.wire 8 47) * a (.virt 1446) := by
  have c13203 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13204 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13205 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_198_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_0
  simp only [← c13203, ← c13204, ← c13205] at e_198_0
  have hr := e_198_0
  linear_combination hr

theorem publicBatchWrapper86_f3604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 7) = a (.wire 8 47) * a (.virt 1447) := by
  have c13206 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13207 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13208 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_198_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_1
  simp only [← c13206, ← c13207, ← c13208] at e_198_1
  have hr := e_198_1
  linear_combination hr

theorem publicBatchWrapper86_f3605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 11) = a (.wire 8 47) * a (.virt 1448) := by
  have c13209 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13210 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13211 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_198_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_2
  simp only [← c13209, ← c13210, ← c13211] at e_198_2
  have hr := e_198_2
  linear_combination hr

theorem publicBatchWrapper86_f3606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 15) = a (.wire 8 47) * a (.virt 1449) := by
  have c13212 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13213 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13214 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_198_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_3
  simp only [← c13212, ← c13213, ← c13214] at e_198_3
  have hr := e_198_3
  linear_combination hr

theorem publicBatchWrapper86_f3607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 19) = a (.wire 8 47) * a (.virt 1451) := by
  have c13215 := (publicBatchWrapper86_copies412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13216 := (publicBatchWrapper86_copies413 a h).1
  have c13217 := (publicBatchWrapper86_copies413 a h).2.1
  have e_198_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_4
  simp only [← c13215, ← c13216, ← c13217] at e_198_4
  have hr := e_198_4
  linear_combination hr

theorem publicBatchWrapper86_f3608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 23) = a (.wire 8 47) * a (.virt 1452) := by
  have c13218 := (publicBatchWrapper86_copies413 a h).2.2.1
  have c13219 := (publicBatchWrapper86_copies413 a h).2.2.2.1
  have c13220 := (publicBatchWrapper86_copies413 a h).2.2.2.2.1
  have e_198_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_5
  simp only [← c13218, ← c13219, ← c13220] at e_198_5
  have hr := e_198_5
  linear_combination hr

theorem publicBatchWrapper86_f3609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 27) = a (.wire 8 47) * a (.virt 1453) := by
  have c13221 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.1
  have c13222 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.1
  have c13223 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.1
  have e_198_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_6
  simp only [← c13221, ← c13222, ← c13223] at e_198_6
  have hr := e_198_6
  linear_combination hr

theorem publicBatchWrapper86_f3610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 31) = a (.wire 8 47) * a (.virt 1454) := by
  have c13224 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.1
  have c13225 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.1
  have c13226 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_198_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_7
  simp only [← c13224, ← c13225, ← c13226] at e_198_7
  have hr := e_198_7
  linear_combination hr

theorem publicBatchWrapper86_f3611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 35) = a (.wire 8 47) * a (.virt 1456) := by
  have c13227 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13228 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13229 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_198_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_8
  simp only [← c13227, ← c13228, ← c13229] at e_198_8
  have hr := e_198_8
  linear_combination hr

theorem publicBatchWrapper86_f3612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 39) = a (.wire 8 47) * a (.virt 1457) := by
  have c13230 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13231 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13232 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_198_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_9
  simp only [← c13230, ← c13231, ← c13232] at e_198_9
  have hr := e_198_9
  linear_combination hr

theorem publicBatchWrapper86_f3613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 43) = a (.wire 8 47) * a (.virt 1458) := by
  have c13233 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13234 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13235 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_198_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_10
  simp only [← c13233, ← c13234, ← c13235] at e_198_10
  have hr := e_198_10
  linear_combination hr

theorem publicBatchWrapper86_f3614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 47) = a (.wire 8 47) * a (.virt 1459) := by
  have c13236 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13237 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13238 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_198_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_11
  simp only [← c13236, ← c13237, ← c13238] at e_198_11
  have hr := e_198_11
  linear_combination hr

theorem publicBatchWrapper86_f3615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 51) = a (.wire 8 47) * a (.virt 1461) := by
  have c13239 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13240 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13241 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_198_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_12
  simp only [← c13239, ← c13240, ← c13241] at e_198_12
  have hr := e_198_12
  linear_combination hr

theorem publicBatchWrapper86_f3616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 55) = a (.wire 8 47) * a (.virt 1462) := by
  have c13242 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13243 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13244 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_198_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_13
  simp only [← c13242, ← c13243, ← c13244] at e_198_13
  have hr := e_198_13
  linear_combination hr

theorem publicBatchWrapper86_f3617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 59) = a (.wire 8 47) * a (.virt 1463) := by
  have c13245 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13246 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13247 := (publicBatchWrapper86_copies413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_198_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_14
  simp only [← c13245, ← c13246, ← c13247] at e_198_14
  have hr := e_198_14
  linear_combination hr

theorem publicBatchWrapper86_f3618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 63) = a (.wire 8 47) * a (.virt 1464) := by
  have c13248 := (publicBatchWrapper86_copies414 a h).1
  have c13249 := (publicBatchWrapper86_copies414 a h).2.1
  have c13250 := (publicBatchWrapper86_copies414 a h).2.2.1
  have e_198_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_15
  simp only [← c13248, ← c13249, ← c13250] at e_198_15
  have hr := e_198_15
  linear_combination hr

theorem publicBatchWrapper86_f3619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 67) = a (.wire 8 47) * a (.virt 1466) := by
  have c13251 := (publicBatchWrapper86_copies414 a h).2.2.2.1
  have c13252 := (publicBatchWrapper86_copies414 a h).2.2.2.2.1
  have c13253 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.1
  have e_198_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_16
  simp only [← c13251, ← c13252, ← c13253] at e_198_16
  have hr := e_198_16
  linear_combination hr

theorem publicBatchWrapper86_f3620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 71) = a (.wire 8 47) * a (.virt 1467) := by
  have c13254 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.1
  have c13255 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.1
  have c13256 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.1
  have e_198_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_17
  simp only [← c13254, ← c13255, ← c13256] at e_198_17
  have hr := e_198_17
  linear_combination hr

theorem publicBatchWrapper86_f3621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 75) = a (.wire 8 47) * a (.virt 1468) := by
  have c13257 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.1
  have c13258 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13259 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_198_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_18
  simp only [← c13257, ← c13258, ← c13259] at e_198_18
  have hr := e_198_18
  linear_combination hr

theorem publicBatchWrapper86_f3622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 198 79) = a (.wire 8 47) * a (.virt 1469) := by
  have c13260 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13261 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13262 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_198_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row198 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_198_19
  simp only [← c13260, ← c13261, ← c13262] at e_198_19
  have hr := e_198_19
  linear_combination hr

theorem publicBatchWrapper86_f3623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 3) = a (.wire 8 47) * a (.virt 1471) := by
  have c13263 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13264 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13265 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_199_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_0
  simp only [← c13263, ← c13264, ← c13265] at e_199_0
  have hr := e_199_0
  linear_combination hr

theorem publicBatchWrapper86_f3624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 7) = a (.wire 8 47) * a (.virt 1472) := by
  have c13266 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13267 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13268 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_199_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_1
  simp only [← c13266, ← c13267, ← c13268] at e_199_1
  have hr := e_199_1
  linear_combination hr

theorem publicBatchWrapper86_f3625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 11) = a (.wire 8 47) * a (.virt 1473) := by
  have c13269 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13270 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13271 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_199_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_2
  simp only [← c13269, ← c13270, ← c13271] at e_199_2
  have hr := e_199_2
  linear_combination hr

theorem publicBatchWrapper86_f3626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 15) = a (.wire 8 47) * a (.virt 1474) := by
  have c13272 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13273 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13274 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_199_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_3
  simp only [← c13272, ← c13273, ← c13274] at e_199_3
  have hr := e_199_3
  linear_combination hr

theorem publicBatchWrapper86_f3627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 19) = a (.wire 8 47) * a (.virt 1476) := by
  have c13275 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13276 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13277 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_199_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_4
  simp only [← c13275, ← c13276, ← c13277] at e_199_4
  have hr := e_199_4
  linear_combination hr

theorem publicBatchWrapper86_f3628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 23) = a (.wire 8 47) * a (.virt 1477) := by
  have c13278 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13279 := (publicBatchWrapper86_copies414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13280 := (publicBatchWrapper86_copies415 a h).1
  have e_199_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_5
  simp only [← c13278, ← c13279, ← c13280] at e_199_5
  have hr := e_199_5
  linear_combination hr

theorem publicBatchWrapper86_f3629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 27) = a (.wire 8 47) * a (.virt 1478) := by
  have c13281 := (publicBatchWrapper86_copies415 a h).2.1
  have c13282 := (publicBatchWrapper86_copies415 a h).2.2.1
  have c13283 := (publicBatchWrapper86_copies415 a h).2.2.2.1
  have e_199_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_6
  simp only [← c13281, ← c13282, ← c13283] at e_199_6
  have hr := e_199_6
  linear_combination hr

theorem publicBatchWrapper86_f3630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 31) = a (.wire 8 47) * a (.virt 1479) := by
  have c13284 := (publicBatchWrapper86_copies415 a h).2.2.2.2.1
  have c13285 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.1
  have c13286 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.1
  have e_199_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_7
  simp only [← c13284, ← c13285, ← c13286] at e_199_7
  have hr := e_199_7
  linear_combination hr

theorem publicBatchWrapper86_f3631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 35) = a (.wire 8 47) * a (.virt 1481) := by
  have c13287 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.1
  have c13288 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.1
  have c13289 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.1
  have e_199_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_8
  simp only [← c13287, ← c13288, ← c13289] at e_199_8
  have hr := e_199_8
  linear_combination hr

theorem publicBatchWrapper86_f3632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 39) = a (.wire 8 47) * a (.virt 1482) := by
  have c13290 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13291 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13292 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_199_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_9
  simp only [← c13290, ← c13291, ← c13292] at e_199_9
  have hr := e_199_9
  linear_combination hr

theorem publicBatchWrapper86_f3633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 43) = a (.wire 8 47) * a (.virt 1483) := by
  have c13293 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13294 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13295 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_199_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_10
  simp only [← c13293, ← c13294, ← c13295] at e_199_10
  have hr := e_199_10
  linear_combination hr

theorem publicBatchWrapper86_f3634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 47) = a (.wire 8 47) * a (.virt 1484) := by
  have c13296 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13297 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13298 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_199_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_11
  simp only [← c13296, ← c13297, ← c13298] at e_199_11
  have hr := e_199_11
  linear_combination hr

theorem publicBatchWrapper86_f3635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 51) = a (.wire 8 47) * a (.virt 1486) := by
  have c13299 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13300 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13301 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_199_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_12
  simp only [← c13299, ← c13300, ← c13301] at e_199_12
  have hr := e_199_12
  linear_combination hr

theorem publicBatchWrapper86_f3636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 55) = a (.wire 8 47) * a (.virt 1487) := by
  have c13302 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13303 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13304 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_199_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_13
  simp only [← c13302, ← c13303, ← c13304] at e_199_13
  have hr := e_199_13
  linear_combination hr

theorem publicBatchWrapper86_f3637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 59) = a (.wire 8 47) * a (.virt 1488) := by
  have c13305 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13306 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13307 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_199_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_14
  simp only [← c13305, ← c13306, ← c13307] at e_199_14
  have hr := e_199_14
  linear_combination hr

theorem publicBatchWrapper86_f3638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 63) = a (.wire 8 47) * a (.virt 1489) := by
  have c13308 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13309 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13310 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_199_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_15
  simp only [← c13308, ← c13309, ← c13310] at e_199_15
  have hr := e_199_15
  linear_combination hr

theorem publicBatchWrapper86_f3639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 67) = a (.wire 8 47) * a (.virt 1491) := by
  have c13311 := (publicBatchWrapper86_copies415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13312 := (publicBatchWrapper86_copies416 a h).1
  have c13313 := (publicBatchWrapper86_copies416 a h).2.1
  have e_199_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_16
  simp only [← c13311, ← c13312, ← c13313] at e_199_16
  have hr := e_199_16
  linear_combination hr

theorem publicBatchWrapper86_f3640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 71) = a (.wire 8 47) * a (.virt 1492) := by
  have c13314 := (publicBatchWrapper86_copies416 a h).2.2.1
  have c13315 := (publicBatchWrapper86_copies416 a h).2.2.2.1
  have c13316 := (publicBatchWrapper86_copies416 a h).2.2.2.2.1
  have e_199_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_17
  simp only [← c13314, ← c13315, ← c13316] at e_199_17
  have hr := e_199_17
  linear_combination hr

theorem publicBatchWrapper86_f3641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 75) = a (.wire 8 47) * a (.virt 1493) := by
  have c13317 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.1
  have c13318 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.1
  have c13319 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.1
  have e_199_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_18
  simp only [← c13317, ← c13318, ← c13319] at e_199_18
  have hr := e_199_18
  linear_combination hr

theorem publicBatchWrapper86_f3642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 199 79) = a (.wire 8 47) * a (.virt 1494) := by
  have c13320 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.1
  have c13321 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.1
  have c13322 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_199_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row199 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_199_19
  simp only [← c13320, ← c13321, ← c13322] at e_199_19
  have hr := e_199_19
  linear_combination hr

theorem publicBatchWrapper86_f3643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 3) = a (.wire 8 47) * a (.virt 1496) := by
  have c13323 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13324 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13325 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_200_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_0
  simp only [← c13323, ← c13324, ← c13325] at e_200_0
  have hr := e_200_0
  linear_combination hr

theorem publicBatchWrapper86_f3644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 7) = a (.wire 8 47) * a (.virt 1497) := by
  have c13326 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13327 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13328 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_200_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_1
  simp only [← c13326, ← c13327, ← c13328] at e_200_1
  have hr := e_200_1
  linear_combination hr

theorem publicBatchWrapper86_f3645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 11) = a (.wire 8 47) * a (.virt 1498) := by
  have c13329 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13330 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13331 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_200_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_2
  simp only [← c13329, ← c13330, ← c13331] at e_200_2
  have hr := e_200_2
  linear_combination hr

theorem publicBatchWrapper86_f3646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 15) = a (.wire 8 47) * a (.virt 1499) := by
  have c13332 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13333 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13334 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_200_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_3
  simp only [← c13332, ← c13333, ← c13334] at e_200_3
  have hr := e_200_3
  linear_combination hr

theorem publicBatchWrapper86_f3647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 19) = a (.wire 8 47) * a (.virt 1501) := by
  have c13335 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13336 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13337 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_200_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_4
  simp only [← c13335, ← c13336, ← c13337] at e_200_4
  have hr := e_200_4
  linear_combination hr

theorem publicBatchWrapper86_f3648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 23) = a (.wire 8 47) * a (.virt 1502) := by
  have c13338 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13339 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13340 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_200_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_5
  simp only [← c13338, ← c13339, ← c13340] at e_200_5
  have hr := e_200_5
  linear_combination hr

theorem publicBatchWrapper86_f3649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 27) = a (.wire 8 47) * a (.virt 1503) := by
  have c13341 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13342 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13343 := (publicBatchWrapper86_copies416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_200_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_6
  simp only [← c13341, ← c13342, ← c13343] at e_200_6
  have hr := e_200_6
  linear_combination hr

theorem publicBatchWrapper86_f3650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 31) = a (.wire 8 47) * a (.virt 1504) := by
  have c13344 := (publicBatchWrapper86_copies417 a h).1
  have c13345 := (publicBatchWrapper86_copies417 a h).2.1
  have c13346 := (publicBatchWrapper86_copies417 a h).2.2.1
  have e_200_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_7
  simp only [← c13344, ← c13345, ← c13346] at e_200_7
  have hr := e_200_7
  linear_combination hr

theorem publicBatchWrapper86_f3651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 35) = a (.wire 8 47) * a (.virt 1506) := by
  have c13347 := (publicBatchWrapper86_copies417 a h).2.2.2.1
  have c13348 := (publicBatchWrapper86_copies417 a h).2.2.2.2.1
  have c13349 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.1
  have e_200_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_8
  simp only [← c13347, ← c13348, ← c13349] at e_200_8
  have hr := e_200_8
  linear_combination hr

theorem publicBatchWrapper86_f3652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 39) = a (.wire 8 47) * a (.virt 1507) := by
  have c13350 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.1
  have c13351 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.1
  have c13352 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.1
  have e_200_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_9
  simp only [← c13350, ← c13351, ← c13352] at e_200_9
  have hr := e_200_9
  linear_combination hr

theorem publicBatchWrapper86_f3653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 43) = a (.wire 8 47) * a (.virt 1508) := by
  have c13353 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.1
  have c13354 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13355 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_200_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_10
  simp only [← c13353, ← c13354, ← c13355] at e_200_10
  have hr := e_200_10
  linear_combination hr

theorem publicBatchWrapper86_f3654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 47) = a (.wire 8 47) * a (.virt 1509) := by
  have c13356 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13357 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13358 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_200_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_11
  simp only [← c13356, ← c13357, ← c13358] at e_200_11
  have hr := e_200_11
  linear_combination hr

theorem publicBatchWrapper86_f3655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 51) = a (.wire 8 47) * a (.virt 1511) := by
  have c13359 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13360 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13361 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_200_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_12
  simp only [← c13359, ← c13360, ← c13361] at e_200_12
  have hr := e_200_12
  linear_combination hr

theorem publicBatchWrapper86_f3656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 55) = a (.wire 8 47) * a (.virt 1512) := by
  have c13362 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13363 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13364 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_200_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_13
  simp only [← c13362, ← c13363, ← c13364] at e_200_13
  have hr := e_200_13
  linear_combination hr

theorem publicBatchWrapper86_f3657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 59) = a (.wire 8 47) * a (.virt 1513) := by
  have c13365 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13366 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13367 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_200_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_14
  simp only [← c13365, ← c13366, ← c13367] at e_200_14
  have hr := e_200_14
  linear_combination hr

theorem publicBatchWrapper86_f3658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 63) = a (.wire 8 47) * a (.virt 1514) := by
  have c13368 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13369 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13370 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_200_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_15
  simp only [← c13368, ← c13369, ← c13370] at e_200_15
  have hr := e_200_15
  linear_combination hr

theorem publicBatchWrapper86_f3659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 67) = a (.wire 8 47) * a (.virt 1516) := by
  have c13371 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13372 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13373 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_200_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_16
  simp only [← c13371, ← c13372, ← c13373] at e_200_16
  have hr := e_200_16
  linear_combination hr

theorem publicBatchWrapper86_f3660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 71) = a (.wire 8 47) * a (.virt 1517) := by
  have c13374 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13375 := (publicBatchWrapper86_copies417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13376 := (publicBatchWrapper86_copies418 a h).1
  have e_200_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_17
  simp only [← c13374, ← c13375, ← c13376] at e_200_17
  have hr := e_200_17
  linear_combination hr

theorem publicBatchWrapper86_f3661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 75) = a (.wire 8 47) * a (.virt 1518) := by
  have c13377 := (publicBatchWrapper86_copies418 a h).2.1
  have c13378 := (publicBatchWrapper86_copies418 a h).2.2.1
  have c13379 := (publicBatchWrapper86_copies418 a h).2.2.2.1
  have e_200_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_18
  simp only [← c13377, ← c13378, ← c13379] at e_200_18
  have hr := e_200_18
  linear_combination hr

theorem publicBatchWrapper86_f3662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 200 79) = a (.wire 8 47) * a (.virt 1519) := by
  have c13380 := (publicBatchWrapper86_copies418 a h).2.2.2.2.1
  have c13381 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.1
  have c13382 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.1
  have e_200_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row200 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_200_19
  simp only [← c13380, ← c13381, ← c13382] at e_200_19
  have hr := e_200_19
  linear_combination hr

theorem publicBatchWrapper86_f3663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 3) = a (.wire 8 47) * a (.virt 1521) := by
  have c13383 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.1
  have c13384 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.1
  have c13385 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.1
  have e_201_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_0
  simp only [← c13383, ← c13384, ← c13385] at e_201_0
  have hr := e_201_0
  linear_combination hr

theorem publicBatchWrapper86_f3664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 7) = a (.wire 8 47) * a (.virt 1522) := by
  have c13386 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13387 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13388 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_201_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_1
  simp only [← c13386, ← c13387, ← c13388] at e_201_1
  have hr := e_201_1
  linear_combination hr

theorem publicBatchWrapper86_f3665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 11) = a (.wire 8 47) * a (.virt 1523) := by
  have c13389 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13390 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13391 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_201_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_2
  simp only [← c13389, ← c13390, ← c13391] at e_201_2
  have hr := e_201_2
  linear_combination hr

theorem publicBatchWrapper86_f3666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 15) = a (.wire 8 47) * a (.virt 1524) := by
  have c13392 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13393 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13394 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_201_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_3
  simp only [← c13392, ← c13393, ← c13394] at e_201_3
  have hr := e_201_3
  linear_combination hr

theorem publicBatchWrapper86_f3667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 19) = a (.wire 8 47) * a (.virt 1526) := by
  have c13395 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13396 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13397 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_201_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_4
  simp only [← c13395, ← c13396, ← c13397] at e_201_4
  have hr := e_201_4
  linear_combination hr

theorem publicBatchWrapper86_f3668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 23) = a (.wire 8 47) * a (.virt 1527) := by
  have c13398 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13399 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13400 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_201_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_5
  simp only [← c13398, ← c13399, ← c13400] at e_201_5
  have hr := e_201_5
  linear_combination hr

theorem publicBatchWrapper86_f3669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 27) = a (.wire 8 47) * a (.virt 1528) := by
  have c13401 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13402 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13403 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_201_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_6
  simp only [← c13401, ← c13402, ← c13403] at e_201_6
  have hr := e_201_6
  linear_combination hr

theorem publicBatchWrapper86_f3670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 31) = a (.wire 8 47) * a (.virt 1529) := by
  have c13404 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13405 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13406 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_201_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_7
  simp only [← c13404, ← c13405, ← c13406] at e_201_7
  have hr := e_201_7
  linear_combination hr

theorem publicBatchWrapper86_f3671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 35) = a (.wire 8 47) * a (.virt 1531) := by
  have c13407 := (publicBatchWrapper86_copies418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13408 := (publicBatchWrapper86_copies419 a h).1
  have c13409 := (publicBatchWrapper86_copies419 a h).2.1
  have e_201_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_8
  simp only [← c13407, ← c13408, ← c13409] at e_201_8
  have hr := e_201_8
  linear_combination hr

theorem publicBatchWrapper86_f3672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 39) = a (.wire 8 47) * a (.virt 1532) := by
  have c13410 := (publicBatchWrapper86_copies419 a h).2.2.1
  have c13411 := (publicBatchWrapper86_copies419 a h).2.2.2.1
  have c13412 := (publicBatchWrapper86_copies419 a h).2.2.2.2.1
  have e_201_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_9
  simp only [← c13410, ← c13411, ← c13412] at e_201_9
  have hr := e_201_9
  linear_combination hr

theorem publicBatchWrapper86_f3673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 43) = a (.wire 8 47) * a (.virt 1533) := by
  have c13413 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.1
  have c13414 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.1
  have c13415 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.1
  have e_201_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_10
  simp only [← c13413, ← c13414, ← c13415] at e_201_10
  have hr := e_201_10
  linear_combination hr

theorem publicBatchWrapper86_f3674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 47) = a (.wire 8 47) * a (.virt 1534) := by
  have c13416 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.1
  have c13417 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.1
  have c13418 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_201_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_11
  simp only [← c13416, ← c13417, ← c13418] at e_201_11
  have hr := e_201_11
  linear_combination hr

theorem publicBatchWrapper86_f3675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 51) = a (.wire 8 47) * a (.virt 1536) := by
  have c13419 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13420 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13421 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_201_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_12
  simp only [← c13419, ← c13420, ← c13421] at e_201_12
  have hr := e_201_12
  linear_combination hr

theorem publicBatchWrapper86_f3676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 55) = a (.wire 8 47) * a (.virt 1537) := by
  have c13422 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13423 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13424 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_201_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_13
  simp only [← c13422, ← c13423, ← c13424] at e_201_13
  have hr := e_201_13
  linear_combination hr

theorem publicBatchWrapper86_f3677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 59) = a (.wire 8 47) * a (.virt 1538) := by
  have c13425 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13426 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13427 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_201_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_14
  simp only [← c13425, ← c13426, ← c13427] at e_201_14
  have hr := e_201_14
  linear_combination hr

theorem publicBatchWrapper86_f3678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 63) = a (.wire 8 47) * a (.virt 1539) := by
  have c13428 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13429 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13430 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_201_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_15
  simp only [← c13428, ← c13429, ← c13430] at e_201_15
  have hr := e_201_15
  linear_combination hr

theorem publicBatchWrapper86_f3679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 67) = a (.wire 8 47) * a (.virt 1541) := by
  have c13431 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13432 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13433 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_201_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_16
  simp only [← c13431, ← c13432, ← c13433] at e_201_16
  have hr := e_201_16
  linear_combination hr

theorem publicBatchWrapper86_f3680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 71) = a (.wire 8 47) * a (.virt 1542) := by
  have c13434 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13435 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13436 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_201_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_17
  simp only [← c13434, ← c13435, ← c13436] at e_201_17
  have hr := e_201_17
  linear_combination hr

theorem publicBatchWrapper86_f3681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 75) = a (.wire 8 47) * a (.virt 1543) := by
  have c13437 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13438 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13439 := (publicBatchWrapper86_copies419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_201_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_18
  simp only [← c13437, ← c13438, ← c13439] at e_201_18
  have hr := e_201_18
  linear_combination hr

theorem publicBatchWrapper86_f3682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 201 79) = a (.wire 8 47) * a (.virt 1544) := by
  have c13440 := (publicBatchWrapper86_copies420 a h).1
  have c13441 := (publicBatchWrapper86_copies420 a h).2.1
  have c13442 := (publicBatchWrapper86_copies420 a h).2.2.1
  have e_201_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row201 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_201_19
  simp only [← c13440, ← c13441, ← c13442] at e_201_19
  have hr := e_201_19
  linear_combination hr

theorem publicBatchWrapper86_f3683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 3) = a (.wire 8 47) * a (.virt 1546) := by
  have c13443 := (publicBatchWrapper86_copies420 a h).2.2.2.1
  have c13444 := (publicBatchWrapper86_copies420 a h).2.2.2.2.1
  have c13445 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.1
  have e_202_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_0
  simp only [← c13443, ← c13444, ← c13445] at e_202_0
  have hr := e_202_0
  linear_combination hr

theorem publicBatchWrapper86_f3684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 7) = a (.wire 8 47) * a (.virt 1547) := by
  have c13446 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.1
  have c13447 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.1
  have c13448 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.1
  have e_202_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_1
  simp only [← c13446, ← c13447, ← c13448] at e_202_1
  have hr := e_202_1
  linear_combination hr

theorem publicBatchWrapper86_f3685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 11) = a (.wire 8 47) * a (.virt 1548) := by
  have c13449 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.1
  have c13450 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13451 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_202_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_2
  simp only [← c13449, ← c13450, ← c13451] at e_202_2
  have hr := e_202_2
  linear_combination hr

theorem publicBatchWrapper86_f3686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 15) = a (.wire 8 47) * a (.virt 1549) := by
  have c13452 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13453 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13454 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_202_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_3
  simp only [← c13452, ← c13453, ← c13454] at e_202_3
  have hr := e_202_3
  linear_combination hr

theorem publicBatchWrapper86_f3687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 19) = a (.wire 8 47) * a (.virt 1551) := by
  have c13455 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13456 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13457 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_202_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_4
  simp only [← c13455, ← c13456, ← c13457] at e_202_4
  have hr := e_202_4
  linear_combination hr

theorem publicBatchWrapper86_f3688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 23) = a (.wire 8 47) * a (.virt 1552) := by
  have c13458 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13459 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13460 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_202_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_5
  simp only [← c13458, ← c13459, ← c13460] at e_202_5
  have hr := e_202_5
  linear_combination hr

theorem publicBatchWrapper86_f3689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 27) = a (.wire 8 47) * a (.virt 1553) := by
  have c13461 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13462 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13463 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_202_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_6
  simp only [← c13461, ← c13462, ← c13463] at e_202_6
  have hr := e_202_6
  linear_combination hr

theorem publicBatchWrapper86_f3690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 31) = a (.wire 8 47) * a (.virt 1554) := by
  have c13464 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13465 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13466 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_202_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_7
  simp only [← c13464, ← c13465, ← c13466] at e_202_7
  have hr := e_202_7
  linear_combination hr

theorem publicBatchWrapper86_f3691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 35) = a (.wire 8 47) * a (.virt 1556) := by
  have c13467 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13468 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13469 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_202_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_8
  simp only [← c13467, ← c13468, ← c13469] at e_202_8
  have hr := e_202_8
  linear_combination hr

theorem publicBatchWrapper86_f3692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 39) = a (.wire 8 47) * a (.virt 1557) := by
  have c13470 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13471 := (publicBatchWrapper86_copies420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13472 := (publicBatchWrapper86_copies421 a h).1
  have e_202_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_9
  simp only [← c13470, ← c13471, ← c13472] at e_202_9
  have hr := e_202_9
  linear_combination hr

theorem publicBatchWrapper86_f3693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 43) = a (.wire 8 47) * a (.virt 1558) := by
  have c13473 := (publicBatchWrapper86_copies421 a h).2.1
  have c13474 := (publicBatchWrapper86_copies421 a h).2.2.1
  have c13475 := (publicBatchWrapper86_copies421 a h).2.2.2.1
  have e_202_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_10
  simp only [← c13473, ← c13474, ← c13475] at e_202_10
  have hr := e_202_10
  linear_combination hr

theorem publicBatchWrapper86_f3694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 47) = a (.wire 8 47) * a (.virt 1559) := by
  have c13476 := (publicBatchWrapper86_copies421 a h).2.2.2.2.1
  have c13477 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.1
  have c13478 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.1
  have e_202_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_11
  simp only [← c13476, ← c13477, ← c13478] at e_202_11
  have hr := e_202_11
  linear_combination hr

theorem publicBatchWrapper86_f3695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 51) = a (.wire 8 47) * a (.virt 1561) := by
  have c13479 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.1
  have c13480 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.1
  have c13481 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.1
  have e_202_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_12
  simp only [← c13479, ← c13480, ← c13481] at e_202_12
  have hr := e_202_12
  linear_combination hr

theorem publicBatchWrapper86_f3696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 55) = a (.wire 8 47) * a (.virt 1562) := by
  have c13482 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13483 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13484 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_202_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_13
  simp only [← c13482, ← c13483, ← c13484] at e_202_13
  have hr := e_202_13
  linear_combination hr

theorem publicBatchWrapper86_f3697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 59) = a (.wire 8 47) * a (.virt 1563) := by
  have c13485 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13486 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13487 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_202_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_14
  simp only [← c13485, ← c13486, ← c13487] at e_202_14
  have hr := e_202_14
  linear_combination hr

theorem publicBatchWrapper86_f3698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 63) = a (.wire 8 47) * a (.virt 1564) := by
  have c13488 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13489 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13490 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_202_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_15
  simp only [← c13488, ← c13489, ← c13490] at e_202_15
  have hr := e_202_15
  linear_combination hr

theorem publicBatchWrapper86_f3699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 67) = a (.wire 8 47) * a (.virt 1566) := by
  have c13491 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13492 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13493 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_202_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_16
  simp only [← c13491, ← c13492, ← c13493] at e_202_16
  have hr := e_202_16
  linear_combination hr

theorem publicBatchWrapper86_f3700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 71) = a (.wire 8 47) * a (.virt 1567) := by
  have c13494 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13495 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13496 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_202_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_17
  simp only [← c13494, ← c13495, ← c13496] at e_202_17
  have hr := e_202_17
  linear_combination hr

theorem publicBatchWrapper86_f3701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 75) = a (.wire 8 47) * a (.virt 1568) := by
  have c13497 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13498 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13499 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_202_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_18
  simp only [← c13497, ← c13498, ← c13499] at e_202_18
  have hr := e_202_18
  linear_combination hr

theorem publicBatchWrapper86_f3702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 202 79) = a (.wire 8 47) * a (.virt 1569) := by
  have c13500 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13501 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13502 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_202_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row202 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_202_19
  simp only [← c13500, ← c13501, ← c13502] at e_202_19
  have hr := e_202_19
  linear_combination hr

theorem publicBatchWrapper86_f3703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 3) = a (.wire 10 3) * a (.virt 1611) := by
  have c13503 := (publicBatchWrapper86_copies421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13504 := (publicBatchWrapper86_copies422 a h).1
  have c13505 := (publicBatchWrapper86_copies422 a h).2.1
  have e_203_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_0
  simp only [← c13503, ← c13504, ← c13505] at e_203_0
  have hr := e_203_0
  linear_combination hr

theorem publicBatchWrapper86_f3704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 7) = a (.wire 10 3) * a (.virt 1612) := by
  have c13506 := (publicBatchWrapper86_copies422 a h).2.2.1
  have c13507 := (publicBatchWrapper86_copies422 a h).2.2.2.1
  have c13508 := (publicBatchWrapper86_copies422 a h).2.2.2.2.1
  have e_203_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_1
  simp only [← c13506, ← c13507, ← c13508] at e_203_1
  have hr := e_203_1
  linear_combination hr

theorem publicBatchWrapper86_f3705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 11) = a (.wire 10 3) * a (.virt 1613) := by
  have c13509 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.1
  have c13510 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.1
  have c13511 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.1
  have e_203_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_2
  simp only [← c13509, ← c13510, ← c13511] at e_203_2
  have hr := e_203_2
  linear_combination hr

theorem publicBatchWrapper86_f3706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 15) = a (.wire 10 3) * a (.virt 1614) := by
  have c13512 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.1
  have c13513 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.1
  have c13514 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_203_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_3
  simp only [← c13512, ← c13513, ← c13514] at e_203_3
  have hr := e_203_3
  linear_combination hr

theorem publicBatchWrapper86_f3707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 19) = a (.wire 10 3) * a (.virt 1616) := by
  have c13515 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13516 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13517 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_203_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_4
  simp only [← c13515, ← c13516, ← c13517] at e_203_4
  have hr := e_203_4
  linear_combination hr

theorem publicBatchWrapper86_f3708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 23) = a (.wire 10 3) * a (.virt 1617) := by
  have c13518 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13519 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13520 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_203_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_5
  simp only [← c13518, ← c13519, ← c13520] at e_203_5
  have hr := e_203_5
  linear_combination hr

theorem publicBatchWrapper86_f3709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 27) = a (.wire 10 3) * a (.virt 1618) := by
  have c13521 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13522 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13523 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_203_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_6
  simp only [← c13521, ← c13522, ← c13523] at e_203_6
  have hr := e_203_6
  linear_combination hr

theorem publicBatchWrapper86_f3710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 31) = a (.wire 10 3) * a (.virt 1619) := by
  have c13524 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13525 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13526 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_203_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_7
  simp only [← c13524, ← c13525, ← c13526] at e_203_7
  have hr := e_203_7
  linear_combination hr

end Plonky2Spec.Generated
