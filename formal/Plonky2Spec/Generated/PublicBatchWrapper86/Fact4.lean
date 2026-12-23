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

theorem publicBatchWrapper86_f3711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 35) = a (.wire 10 3) * a (.virt 1621) := by
  have c13527 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13528 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13529 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_203_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_8
  simp only [← c13527, ← c13528, ← c13529] at e_203_8
  have hr := e_203_8
  linear_combination hr

theorem publicBatchWrapper86_f3712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 39) = a (.wire 10 3) * a (.virt 1622) := by
  have c13530 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13531 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13532 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_203_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_9
  simp only [← c13530, ← c13531, ← c13532] at e_203_9
  have hr := e_203_9
  linear_combination hr

theorem publicBatchWrapper86_f3713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 43) = a (.wire 10 3) * a (.virt 1623) := by
  have c13533 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13534 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13535 := (publicBatchWrapper86_copies422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_203_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_10
  simp only [← c13533, ← c13534, ← c13535] at e_203_10
  have hr := e_203_10
  linear_combination hr

theorem publicBatchWrapper86_f3714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 47) = a (.wire 10 3) * a (.virt 1624) := by
  have c13536 := (publicBatchWrapper86_copies423 a h).1
  have c13537 := (publicBatchWrapper86_copies423 a h).2.1
  have c13538 := (publicBatchWrapper86_copies423 a h).2.2.1
  have e_203_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_11
  simp only [← c13536, ← c13537, ← c13538] at e_203_11
  have hr := e_203_11
  linear_combination hr

theorem publicBatchWrapper86_f3715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 51) = a (.wire 10 3) * a (.virt 1626) := by
  have c13539 := (publicBatchWrapper86_copies423 a h).2.2.2.1
  have c13540 := (publicBatchWrapper86_copies423 a h).2.2.2.2.1
  have c13541 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.1
  have e_203_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_12
  simp only [← c13539, ← c13540, ← c13541] at e_203_12
  have hr := e_203_12
  linear_combination hr

theorem publicBatchWrapper86_f3716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 55) = a (.wire 10 3) * a (.virt 1627) := by
  have c13542 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.1
  have c13543 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.1
  have c13544 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.1
  have e_203_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_13
  simp only [← c13542, ← c13543, ← c13544] at e_203_13
  have hr := e_203_13
  linear_combination hr

theorem publicBatchWrapper86_f3717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 59) = a (.wire 10 3) * a (.virt 1628) := by
  have c13545 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.1
  have c13546 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13547 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_203_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_14
  simp only [← c13545, ← c13546, ← c13547] at e_203_14
  have hr := e_203_14
  linear_combination hr

theorem publicBatchWrapper86_f3718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 63) = a (.wire 10 3) * a (.virt 1629) := by
  have c13548 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13549 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13550 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_203_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_15
  simp only [← c13548, ← c13549, ← c13550] at e_203_15
  have hr := e_203_15
  linear_combination hr

theorem publicBatchWrapper86_f3719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 67) = a (.wire 10 3) * a (.virt 1631) := by
  have c13551 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13552 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13553 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_203_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_16
  simp only [← c13551, ← c13552, ← c13553] at e_203_16
  have hr := e_203_16
  linear_combination hr

theorem publicBatchWrapper86_f3720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 71) = a (.wire 10 3) * a (.virt 1632) := by
  have c13554 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13555 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13556 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_203_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_17
  simp only [← c13554, ← c13555, ← c13556] at e_203_17
  have hr := e_203_17
  linear_combination hr

theorem publicBatchWrapper86_f3721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 75) = a (.wire 10 3) * a (.virt 1633) := by
  have c13557 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13558 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13559 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_203_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_18
  simp only [← c13557, ← c13558, ← c13559] at e_203_18
  have hr := e_203_18
  linear_combination hr

theorem publicBatchWrapper86_f3722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 203 79) = a (.wire 10 3) * a (.virt 1634) := by
  have c13560 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13561 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13562 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_203_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row203 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_203_19
  simp only [← c13560, ← c13561, ← c13562] at e_203_19
  have hr := e_203_19
  linear_combination hr

theorem publicBatchWrapper86_f3723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 3) = a (.wire 10 3) * a (.virt 1636) := by
  have c13563 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13564 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13565 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_204_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_0
  simp only [← c13563, ← c13564, ← c13565] at e_204_0
  have hr := e_204_0
  linear_combination hr

theorem publicBatchWrapper86_f3724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 7) = a (.wire 10 3) * a (.virt 1637) := by
  have c13566 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13567 := (publicBatchWrapper86_copies423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13568 := (publicBatchWrapper86_copies424 a h).1
  have e_204_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_1
  simp only [← c13566, ← c13567, ← c13568] at e_204_1
  have hr := e_204_1
  linear_combination hr

theorem publicBatchWrapper86_f3725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 11) = a (.wire 10 3) * a (.virt 1638) := by
  have c13569 := (publicBatchWrapper86_copies424 a h).2.1
  have c13570 := (publicBatchWrapper86_copies424 a h).2.2.1
  have c13571 := (publicBatchWrapper86_copies424 a h).2.2.2.1
  have e_204_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_2
  simp only [← c13569, ← c13570, ← c13571] at e_204_2
  have hr := e_204_2
  linear_combination hr

theorem publicBatchWrapper86_f3726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 15) = a (.wire 10 3) * a (.virt 1639) := by
  have c13572 := (publicBatchWrapper86_copies424 a h).2.2.2.2.1
  have c13573 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.1
  have c13574 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.1
  have e_204_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_3
  simp only [← c13572, ← c13573, ← c13574] at e_204_3
  have hr := e_204_3
  linear_combination hr

theorem publicBatchWrapper86_f3727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 19) = a (.wire 10 3) * a (.virt 1641) := by
  have c13575 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.1
  have c13576 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.1
  have c13577 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.1
  have e_204_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_4
  simp only [← c13575, ← c13576, ← c13577] at e_204_4
  have hr := e_204_4
  linear_combination hr

theorem publicBatchWrapper86_f3728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 23) = a (.wire 10 3) * a (.virt 1642) := by
  have c13578 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13579 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13580 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_204_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_5
  simp only [← c13578, ← c13579, ← c13580] at e_204_5
  have hr := e_204_5
  linear_combination hr

theorem publicBatchWrapper86_f3729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 27) = a (.wire 10 3) * a (.virt 1643) := by
  have c13581 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13582 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13583 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_204_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_6
  simp only [← c13581, ← c13582, ← c13583] at e_204_6
  have hr := e_204_6
  linear_combination hr

theorem publicBatchWrapper86_f3730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 31) = a (.wire 10 3) * a (.virt 1644) := by
  have c13584 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13585 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13586 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_204_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_7
  simp only [← c13584, ← c13585, ← c13586] at e_204_7
  have hr := e_204_7
  linear_combination hr

theorem publicBatchWrapper86_f3731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 35) = a (.wire 10 3) * a (.virt 1646) := by
  have c13587 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13588 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13589 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_204_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_8
  simp only [← c13587, ← c13588, ← c13589] at e_204_8
  have hr := e_204_8
  linear_combination hr

theorem publicBatchWrapper86_f3732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 39) = a (.wire 10 3) * a (.virt 1647) := by
  have c13590 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13591 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13592 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_204_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_9
  simp only [← c13590, ← c13591, ← c13592] at e_204_9
  have hr := e_204_9
  linear_combination hr

theorem publicBatchWrapper86_f3733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 43) = a (.wire 10 3) * a (.virt 1648) := by
  have c13593 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13594 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13595 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_204_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_10
  simp only [← c13593, ← c13594, ← c13595] at e_204_10
  have hr := e_204_10
  linear_combination hr

theorem publicBatchWrapper86_f3734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 47) = a (.wire 10 3) * a (.virt 1649) := by
  have c13596 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13597 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13598 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_204_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_11
  simp only [← c13596, ← c13597, ← c13598] at e_204_11
  have hr := e_204_11
  linear_combination hr

theorem publicBatchWrapper86_f3735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 51) = a (.wire 10 3) * a (.virt 1651) := by
  have c13599 := (publicBatchWrapper86_copies424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13600 := (publicBatchWrapper86_copies425 a h).1
  have c13601 := (publicBatchWrapper86_copies425 a h).2.1
  have e_204_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_12
  simp only [← c13599, ← c13600, ← c13601] at e_204_12
  have hr := e_204_12
  linear_combination hr

theorem publicBatchWrapper86_f3736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 55) = a (.wire 10 3) * a (.virt 1652) := by
  have c13602 := (publicBatchWrapper86_copies425 a h).2.2.1
  have c13603 := (publicBatchWrapper86_copies425 a h).2.2.2.1
  have c13604 := (publicBatchWrapper86_copies425 a h).2.2.2.2.1
  have e_204_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_13
  simp only [← c13602, ← c13603, ← c13604] at e_204_13
  have hr := e_204_13
  linear_combination hr

theorem publicBatchWrapper86_f3737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 59) = a (.wire 10 3) * a (.virt 1653) := by
  have c13605 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.1
  have c13606 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.1
  have c13607 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.1
  have e_204_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_14
  simp only [← c13605, ← c13606, ← c13607] at e_204_14
  have hr := e_204_14
  linear_combination hr

theorem publicBatchWrapper86_f3738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 63) = a (.wire 10 3) * a (.virt 1654) := by
  have c13608 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.1
  have c13609 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.1
  have c13610 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_204_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_15
  simp only [← c13608, ← c13609, ← c13610] at e_204_15
  have hr := e_204_15
  linear_combination hr

theorem publicBatchWrapper86_f3739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 67) = a (.wire 10 3) * a (.virt 1656) := by
  have c13611 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13612 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13613 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_204_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_16
  simp only [← c13611, ← c13612, ← c13613] at e_204_16
  have hr := e_204_16
  linear_combination hr

theorem publicBatchWrapper86_f3740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 71) = a (.wire 10 3) * a (.virt 1657) := by
  have c13614 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13615 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13616 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_204_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_17
  simp only [← c13614, ← c13615, ← c13616] at e_204_17
  have hr := e_204_17
  linear_combination hr

theorem publicBatchWrapper86_f3741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 75) = a (.wire 10 3) * a (.virt 1658) := by
  have c13617 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13618 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13619 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_204_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_18
  simp only [← c13617, ← c13618, ← c13619] at e_204_18
  have hr := e_204_18
  linear_combination hr

theorem publicBatchWrapper86_f3742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 204 79) = a (.wire 10 3) * a (.virt 1659) := by
  have c13620 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13621 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13622 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_204_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row204 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_204_19
  simp only [← c13620, ← c13621, ← c13622] at e_204_19
  have hr := e_204_19
  linear_combination hr

theorem publicBatchWrapper86_f3743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 3) = a (.wire 10 3) * a (.virt 1661) := by
  have c13623 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13624 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13625 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_205_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_0
  simp only [← c13623, ← c13624, ← c13625] at e_205_0
  have hr := e_205_0
  linear_combination hr

theorem publicBatchWrapper86_f3744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 7) = a (.wire 10 3) * a (.virt 1662) := by
  have c13626 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13627 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13628 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_205_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_1
  simp only [← c13626, ← c13627, ← c13628] at e_205_1
  have hr := e_205_1
  linear_combination hr

theorem publicBatchWrapper86_f3745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 11) = a (.wire 10 3) * a (.virt 1663) := by
  have c13629 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13630 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13631 := (publicBatchWrapper86_copies425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_205_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_2
  simp only [← c13629, ← c13630, ← c13631] at e_205_2
  have hr := e_205_2
  linear_combination hr

theorem publicBatchWrapper86_f3746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 15) = a (.wire 10 3) * a (.virt 1664) := by
  have c13632 := (publicBatchWrapper86_copies426 a h).1
  have c13633 := (publicBatchWrapper86_copies426 a h).2.1
  have c13634 := (publicBatchWrapper86_copies426 a h).2.2.1
  have e_205_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_3
  simp only [← c13632, ← c13633, ← c13634] at e_205_3
  have hr := e_205_3
  linear_combination hr

theorem publicBatchWrapper86_f3747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 19) = a (.wire 10 3) * a (.virt 1666) := by
  have c13635 := (publicBatchWrapper86_copies426 a h).2.2.2.1
  have c13636 := (publicBatchWrapper86_copies426 a h).2.2.2.2.1
  have c13637 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.1
  have e_205_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_4
  simp only [← c13635, ← c13636, ← c13637] at e_205_4
  have hr := e_205_4
  linear_combination hr

theorem publicBatchWrapper86_f3748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 23) = a (.wire 10 3) * a (.virt 1667) := by
  have c13638 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.1
  have c13639 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.1
  have c13640 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.1
  have e_205_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_5
  simp only [← c13638, ← c13639, ← c13640] at e_205_5
  have hr := e_205_5
  linear_combination hr

theorem publicBatchWrapper86_f3749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 27) = a (.wire 10 3) * a (.virt 1668) := by
  have c13641 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.1
  have c13642 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13643 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_205_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_6
  simp only [← c13641, ← c13642, ← c13643] at e_205_6
  have hr := e_205_6
  linear_combination hr

theorem publicBatchWrapper86_f3750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 31) = a (.wire 10 3) * a (.virt 1669) := by
  have c13644 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13645 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13646 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_205_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_7
  simp only [← c13644, ← c13645, ← c13646] at e_205_7
  have hr := e_205_7
  linear_combination hr

theorem publicBatchWrapper86_f3751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 35) = a (.wire 10 3) * a (.virt 1671) := by
  have c13647 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13648 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13649 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_205_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_8
  simp only [← c13647, ← c13648, ← c13649] at e_205_8
  have hr := e_205_8
  linear_combination hr

theorem publicBatchWrapper86_f3752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 39) = a (.wire 10 3) * a (.virt 1672) := by
  have c13650 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13651 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13652 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_205_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_9
  simp only [← c13650, ← c13651, ← c13652] at e_205_9
  have hr := e_205_9
  linear_combination hr

theorem publicBatchWrapper86_f3753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 43) = a (.wire 10 3) * a (.virt 1673) := by
  have c13653 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13654 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13655 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_205_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_10
  simp only [← c13653, ← c13654, ← c13655] at e_205_10
  have hr := e_205_10
  linear_combination hr

theorem publicBatchWrapper86_f3754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 47) = a (.wire 10 3) * a (.virt 1674) := by
  have c13656 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13657 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13658 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_205_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_11
  simp only [← c13656, ← c13657, ← c13658] at e_205_11
  have hr := e_205_11
  linear_combination hr

theorem publicBatchWrapper86_f3755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 51) = a (.wire 10 3) * a (.virt 1676) := by
  have c13659 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13660 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13661 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_205_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_12
  simp only [← c13659, ← c13660, ← c13661] at e_205_12
  have hr := e_205_12
  linear_combination hr

theorem publicBatchWrapper86_f3756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 55) = a (.wire 10 3) * a (.virt 1677) := by
  have c13662 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13663 := (publicBatchWrapper86_copies426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13664 := (publicBatchWrapper86_copies427 a h).1
  have e_205_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_13
  simp only [← c13662, ← c13663, ← c13664] at e_205_13
  have hr := e_205_13
  linear_combination hr

theorem publicBatchWrapper86_f3757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 59) = a (.wire 10 3) * a (.virt 1678) := by
  have c13665 := (publicBatchWrapper86_copies427 a h).2.1
  have c13666 := (publicBatchWrapper86_copies427 a h).2.2.1
  have c13667 := (publicBatchWrapper86_copies427 a h).2.2.2.1
  have e_205_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_14
  simp only [← c13665, ← c13666, ← c13667] at e_205_14
  have hr := e_205_14
  linear_combination hr

theorem publicBatchWrapper86_f3758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 63) = a (.wire 10 3) * a (.virt 1679) := by
  have c13668 := (publicBatchWrapper86_copies427 a h).2.2.2.2.1
  have c13669 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.1
  have c13670 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.1
  have e_205_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_15
  simp only [← c13668, ← c13669, ← c13670] at e_205_15
  have hr := e_205_15
  linear_combination hr

theorem publicBatchWrapper86_f3759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 67) = a (.wire 10 3) * a (.virt 1681) := by
  have c13671 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.1
  have c13672 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.1
  have c13673 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.1
  have e_205_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_16
  simp only [← c13671, ← c13672, ← c13673] at e_205_16
  have hr := e_205_16
  linear_combination hr

theorem publicBatchWrapper86_f3760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 71) = a (.wire 10 3) * a (.virt 1682) := by
  have c13674 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13675 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13676 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_205_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_17
  simp only [← c13674, ← c13675, ← c13676] at e_205_17
  have hr := e_205_17
  linear_combination hr

theorem publicBatchWrapper86_f3761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 75) = a (.wire 10 3) * a (.virt 1683) := by
  have c13677 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13678 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13679 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_205_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_18
  simp only [← c13677, ← c13678, ← c13679] at e_205_18
  have hr := e_205_18
  linear_combination hr

theorem publicBatchWrapper86_f3762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 205 79) = a (.wire 10 3) * a (.virt 1684) := by
  have c13680 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13681 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13682 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_205_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row205 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_205_19
  simp only [← c13680, ← c13681, ← c13682] at e_205_19
  have hr := e_205_19
  linear_combination hr

theorem publicBatchWrapper86_f3763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 3) = a (.wire 10 3) * a (.virt 1686) := by
  have c13683 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13684 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13685 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_206_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_0
  simp only [← c13683, ← c13684, ← c13685] at e_206_0
  have hr := e_206_0
  linear_combination hr

theorem publicBatchWrapper86_f3764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 7) = a (.wire 10 3) * a (.virt 1687) := by
  have c13686 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13687 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13688 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_206_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_1
  simp only [← c13686, ← c13687, ← c13688] at e_206_1
  have hr := e_206_1
  linear_combination hr

theorem publicBatchWrapper86_f3765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 11) = a (.wire 10 3) * a (.virt 1688) := by
  have c13689 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13690 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13691 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_206_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_2
  simp only [← c13689, ← c13690, ← c13691] at e_206_2
  have hr := e_206_2
  linear_combination hr

theorem publicBatchWrapper86_f3766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 15) = a (.wire 10 3) * a (.virt 1689) := by
  have c13692 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13693 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13694 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_206_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_3
  simp only [← c13692, ← c13693, ← c13694] at e_206_3
  have hr := e_206_3
  linear_combination hr

theorem publicBatchWrapper86_f3767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 19) = a (.wire 10 3) * a (.virt 1691) := by
  have c13695 := (publicBatchWrapper86_copies427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13696 := (publicBatchWrapper86_copies428 a h).1
  have c13697 := (publicBatchWrapper86_copies428 a h).2.1
  have e_206_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_4
  simp only [← c13695, ← c13696, ← c13697] at e_206_4
  have hr := e_206_4
  linear_combination hr

theorem publicBatchWrapper86_f3768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 23) = a (.wire 10 3) * a (.virt 1692) := by
  have c13698 := (publicBatchWrapper86_copies428 a h).2.2.1
  have c13699 := (publicBatchWrapper86_copies428 a h).2.2.2.1
  have c13700 := (publicBatchWrapper86_copies428 a h).2.2.2.2.1
  have e_206_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_5
  simp only [← c13698, ← c13699, ← c13700] at e_206_5
  have hr := e_206_5
  linear_combination hr

theorem publicBatchWrapper86_f3769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 27) = a (.wire 10 3) * a (.virt 1693) := by
  have c13701 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.1
  have c13702 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.1
  have c13703 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.1
  have e_206_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_6
  simp only [← c13701, ← c13702, ← c13703] at e_206_6
  have hr := e_206_6
  linear_combination hr

theorem publicBatchWrapper86_f3770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 31) = a (.wire 10 3) * a (.virt 1694) := by
  have c13704 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.1
  have c13705 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.1
  have c13706 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_206_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_7
  simp only [← c13704, ← c13705, ← c13706] at e_206_7
  have hr := e_206_7
  linear_combination hr

theorem publicBatchWrapper86_f3771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 35) = a (.wire 10 3) * a (.virt 1696) := by
  have c13707 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13708 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13709 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_206_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_8
  simp only [← c13707, ← c13708, ← c13709] at e_206_8
  have hr := e_206_8
  linear_combination hr

theorem publicBatchWrapper86_f3772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 39) = a (.wire 10 3) * a (.virt 1697) := by
  have c13710 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13711 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13712 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_206_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_9
  simp only [← c13710, ← c13711, ← c13712] at e_206_9
  have hr := e_206_9
  linear_combination hr

theorem publicBatchWrapper86_f3773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 43) = a (.wire 10 3) * a (.virt 1698) := by
  have c13713 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13714 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13715 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_206_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_10
  simp only [← c13713, ← c13714, ← c13715] at e_206_10
  have hr := e_206_10
  linear_combination hr

theorem publicBatchWrapper86_f3774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 47) = a (.wire 10 3) * a (.virt 1699) := by
  have c13716 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13717 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13718 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_206_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_11
  simp only [← c13716, ← c13717, ← c13718] at e_206_11
  have hr := e_206_11
  linear_combination hr

theorem publicBatchWrapper86_f3775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 51) = a (.wire 10 3) * a (.virt 1701) := by
  have c13719 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13720 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13721 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_206_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_12
  simp only [← c13719, ← c13720, ← c13721] at e_206_12
  have hr := e_206_12
  linear_combination hr

theorem publicBatchWrapper86_f3776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 55) = a (.wire 10 3) * a (.virt 1702) := by
  have c13722 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13723 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13724 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_206_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_13
  simp only [← c13722, ← c13723, ← c13724] at e_206_13
  have hr := e_206_13
  linear_combination hr

theorem publicBatchWrapper86_f3777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 59) = a (.wire 10 3) * a (.virt 1703) := by
  have c13725 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13726 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13727 := (publicBatchWrapper86_copies428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_206_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_14
  simp only [← c13725, ← c13726, ← c13727] at e_206_14
  have hr := e_206_14
  linear_combination hr

theorem publicBatchWrapper86_f3778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 63) = a (.wire 10 3) * a (.virt 1704) := by
  have c13728 := (publicBatchWrapper86_copies429 a h).1
  have c13729 := (publicBatchWrapper86_copies429 a h).2.1
  have c13730 := (publicBatchWrapper86_copies429 a h).2.2.1
  have e_206_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_15
  simp only [← c13728, ← c13729, ← c13730] at e_206_15
  have hr := e_206_15
  linear_combination hr

theorem publicBatchWrapper86_f3779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 67) = a (.wire 10 3) * a (.virt 1706) := by
  have c13731 := (publicBatchWrapper86_copies429 a h).2.2.2.1
  have c13732 := (publicBatchWrapper86_copies429 a h).2.2.2.2.1
  have c13733 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.1
  have e_206_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_16
  simp only [← c13731, ← c13732, ← c13733] at e_206_16
  have hr := e_206_16
  linear_combination hr

theorem publicBatchWrapper86_f3780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 71) = a (.wire 10 3) * a (.virt 1707) := by
  have c13734 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.1
  have c13735 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.1
  have c13736 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.1
  have e_206_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_17
  simp only [← c13734, ← c13735, ← c13736] at e_206_17
  have hr := e_206_17
  linear_combination hr

theorem publicBatchWrapper86_f3781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 75) = a (.wire 10 3) * a (.virt 1708) := by
  have c13737 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.1
  have c13738 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13739 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_206_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_18
  simp only [← c13737, ← c13738, ← c13739] at e_206_18
  have hr := e_206_18
  linear_combination hr

theorem publicBatchWrapper86_f3782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 206 79) = a (.wire 10 3) * a (.virt 1709) := by
  have c13740 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13741 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13742 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_206_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row206 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_206_19
  simp only [← c13740, ← c13741, ← c13742] at e_206_19
  have hr := e_206_19
  linear_combination hr

theorem publicBatchWrapper86_f3783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 3) = a (.wire 10 3) * a (.virt 1711) := by
  have c13743 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13744 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13745 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_207_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_0
  simp only [← c13743, ← c13744, ← c13745] at e_207_0
  have hr := e_207_0
  linear_combination hr

theorem publicBatchWrapper86_f3784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 7) = a (.wire 10 3) * a (.virt 1712) := by
  have c13746 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13747 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13748 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_207_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_1
  simp only [← c13746, ← c13747, ← c13748] at e_207_1
  have hr := e_207_1
  linear_combination hr

theorem publicBatchWrapper86_f3785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 11) = a (.wire 10 3) * a (.virt 1713) := by
  have c13749 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13750 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13751 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_207_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_2
  simp only [← c13749, ← c13750, ← c13751] at e_207_2
  have hr := e_207_2
  linear_combination hr

theorem publicBatchWrapper86_f3786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 15) = a (.wire 10 3) * a (.virt 1714) := by
  have c13752 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13753 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13754 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_207_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_3
  simp only [← c13752, ← c13753, ← c13754] at e_207_3
  have hr := e_207_3
  linear_combination hr

theorem publicBatchWrapper86_f3787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 19) = a (.wire 10 3) * a (.virt 1716) := by
  have c13755 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13756 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13757 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_207_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_4
  simp only [← c13755, ← c13756, ← c13757] at e_207_4
  have hr := e_207_4
  linear_combination hr

theorem publicBatchWrapper86_f3788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 23) = a (.wire 10 3) * a (.virt 1717) := by
  have c13758 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13759 := (publicBatchWrapper86_copies429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13760 := (publicBatchWrapper86_copies430 a h).1
  have e_207_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_5
  simp only [← c13758, ← c13759, ← c13760] at e_207_5
  have hr := e_207_5
  linear_combination hr

theorem publicBatchWrapper86_f3789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 27) = a (.wire 10 3) * a (.virt 1718) := by
  have c13761 := (publicBatchWrapper86_copies430 a h).2.1
  have c13762 := (publicBatchWrapper86_copies430 a h).2.2.1
  have c13763 := (publicBatchWrapper86_copies430 a h).2.2.2.1
  have e_207_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_6
  simp only [← c13761, ← c13762, ← c13763] at e_207_6
  have hr := e_207_6
  linear_combination hr

theorem publicBatchWrapper86_f3790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 31) = a (.wire 10 3) * a (.virt 1719) := by
  have c13764 := (publicBatchWrapper86_copies430 a h).2.2.2.2.1
  have c13765 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.1
  have c13766 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.1
  have e_207_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_7
  simp only [← c13764, ← c13765, ← c13766] at e_207_7
  have hr := e_207_7
  linear_combination hr

theorem publicBatchWrapper86_f3791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 35) = a (.wire 10 3) * a (.virt 1721) := by
  have c13767 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.1
  have c13768 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.1
  have c13769 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.1
  have e_207_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_8
  simp only [← c13767, ← c13768, ← c13769] at e_207_8
  have hr := e_207_8
  linear_combination hr

theorem publicBatchWrapper86_f3792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 39) = a (.wire 10 3) * a (.virt 1722) := by
  have c13770 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13771 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13772 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_207_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_9
  simp only [← c13770, ← c13771, ← c13772] at e_207_9
  have hr := e_207_9
  linear_combination hr

theorem publicBatchWrapper86_f3793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 43) = a (.wire 10 3) * a (.virt 1723) := by
  have c13773 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13774 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13775 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_207_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_10
  simp only [← c13773, ← c13774, ← c13775] at e_207_10
  have hr := e_207_10
  linear_combination hr

theorem publicBatchWrapper86_f3794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 47) = a (.wire 10 3) * a (.virt 1724) := by
  have c13776 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13777 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13778 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_207_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_11
  simp only [← c13776, ← c13777, ← c13778] at e_207_11
  have hr := e_207_11
  linear_combination hr

theorem publicBatchWrapper86_f3795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 51) = a (.wire 10 3) * a (.virt 1726) := by
  have c13779 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13780 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13781 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_207_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_12
  simp only [← c13779, ← c13780, ← c13781] at e_207_12
  have hr := e_207_12
  linear_combination hr

theorem publicBatchWrapper86_f3796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 55) = a (.wire 10 3) * a (.virt 1727) := by
  have c13782 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13783 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13784 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_207_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_13
  simp only [← c13782, ← c13783, ← c13784] at e_207_13
  have hr := e_207_13
  linear_combination hr

theorem publicBatchWrapper86_f3797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 59) = a (.wire 10 3) * a (.virt 1728) := by
  have c13785 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13786 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13787 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_207_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_14
  simp only [← c13785, ← c13786, ← c13787] at e_207_14
  have hr := e_207_14
  linear_combination hr

theorem publicBatchWrapper86_f3798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 63) = a (.wire 10 3) * a (.virt 1729) := by
  have c13788 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13789 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13790 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_207_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_15
  simp only [← c13788, ← c13789, ← c13790] at e_207_15
  have hr := e_207_15
  linear_combination hr

theorem publicBatchWrapper86_f3799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 67) = a (.wire 10 3) * a (.virt 1731) := by
  have c13791 := (publicBatchWrapper86_copies430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13792 := (publicBatchWrapper86_copies431 a h).1
  have c13793 := (publicBatchWrapper86_copies431 a h).2.1
  have e_207_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_16
  simp only [← c13791, ← c13792, ← c13793] at e_207_16
  have hr := e_207_16
  linear_combination hr

theorem publicBatchWrapper86_f3800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 71) = a (.wire 10 3) * a (.virt 1732) := by
  have c13794 := (publicBatchWrapper86_copies431 a h).2.2.1
  have c13795 := (publicBatchWrapper86_copies431 a h).2.2.2.1
  have c13796 := (publicBatchWrapper86_copies431 a h).2.2.2.2.1
  have e_207_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_17
  simp only [← c13794, ← c13795, ← c13796] at e_207_17
  have hr := e_207_17
  linear_combination hr

theorem publicBatchWrapper86_f3801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 75) = a (.wire 10 3) * a (.virt 1733) := by
  have c13797 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.1
  have c13798 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.1
  have c13799 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.1
  have e_207_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_18
  simp only [← c13797, ← c13798, ← c13799] at e_207_18
  have hr := e_207_18
  linear_combination hr

theorem publicBatchWrapper86_f3802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 207 79) = a (.wire 10 3) * a (.virt 1734) := by
  have c13800 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.1
  have c13801 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.1
  have c13802 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_207_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row207 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_207_19
  simp only [← c13800, ← c13801, ← c13802] at e_207_19
  have hr := e_207_19
  linear_combination hr

theorem publicBatchWrapper86_f3803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 3) = a (.wire 10 3) * a (.virt 1736) := by
  have c13803 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13804 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13805 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_208_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_0
  simp only [← c13803, ← c13804, ← c13805] at e_208_0
  have hr := e_208_0
  linear_combination hr

theorem publicBatchWrapper86_f3804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 7) = a (.wire 10 3) * a (.virt 1737) := by
  have c13806 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13807 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13808 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_208_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_1
  simp only [← c13806, ← c13807, ← c13808] at e_208_1
  have hr := e_208_1
  linear_combination hr

theorem publicBatchWrapper86_f3805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 11) = a (.wire 10 3) * a (.virt 1738) := by
  have c13809 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13810 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13811 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_208_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_2
  simp only [← c13809, ← c13810, ← c13811] at e_208_2
  have hr := e_208_2
  linear_combination hr

theorem publicBatchWrapper86_f3806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 15) = a (.wire 10 3) * a (.virt 1739) := by
  have c13812 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13813 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13814 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_208_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_3
  simp only [← c13812, ← c13813, ← c13814] at e_208_3
  have hr := e_208_3
  linear_combination hr

theorem publicBatchWrapper86_f3807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 19) = a (.wire 10 3) * a (.virt 1741) := by
  have c13815 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13816 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13817 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_208_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_4
  simp only [← c13815, ← c13816, ← c13817] at e_208_4
  have hr := e_208_4
  linear_combination hr

theorem publicBatchWrapper86_f3808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 23) = a (.wire 10 3) * a (.virt 1742) := by
  have c13818 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13819 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13820 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_208_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_5
  simp only [← c13818, ← c13819, ← c13820] at e_208_5
  have hr := e_208_5
  linear_combination hr

theorem publicBatchWrapper86_f3809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 27) = a (.wire 10 3) * a (.virt 1743) := by
  have c13821 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13822 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13823 := (publicBatchWrapper86_copies431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_208_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_6
  simp only [← c13821, ← c13822, ← c13823] at e_208_6
  have hr := e_208_6
  linear_combination hr

theorem publicBatchWrapper86_f3810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 31) = a (.wire 10 3) * a (.virt 1744) := by
  have c13824 := (publicBatchWrapper86_copies432 a h).1
  have c13825 := (publicBatchWrapper86_copies432 a h).2.1
  have c13826 := (publicBatchWrapper86_copies432 a h).2.2.1
  have e_208_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_7
  simp only [← c13824, ← c13825, ← c13826] at e_208_7
  have hr := e_208_7
  linear_combination hr

theorem publicBatchWrapper86_f3811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 35) = a (.wire 10 3) * a (.virt 1746) := by
  have c13827 := (publicBatchWrapper86_copies432 a h).2.2.2.1
  have c13828 := (publicBatchWrapper86_copies432 a h).2.2.2.2.1
  have c13829 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.1
  have e_208_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_8
  simp only [← c13827, ← c13828, ← c13829] at e_208_8
  have hr := e_208_8
  linear_combination hr

theorem publicBatchWrapper86_f3812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 39) = a (.wire 10 3) * a (.virt 1747) := by
  have c13830 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.1
  have c13831 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.1
  have c13832 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.1
  have e_208_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_9
  simp only [← c13830, ← c13831, ← c13832] at e_208_9
  have hr := e_208_9
  linear_combination hr

theorem publicBatchWrapper86_f3813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 43) = a (.wire 10 3) * a (.virt 1748) := by
  have c13833 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.1
  have c13834 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13835 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_208_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_10
  simp only [← c13833, ← c13834, ← c13835] at e_208_10
  have hr := e_208_10
  linear_combination hr

theorem publicBatchWrapper86_f3814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 47) = a (.wire 10 3) * a (.virt 1749) := by
  have c13836 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13837 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13838 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_208_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_11
  simp only [← c13836, ← c13837, ← c13838] at e_208_11
  have hr := e_208_11
  linear_combination hr

theorem publicBatchWrapper86_f3815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 51) = a (.wire 10 3) * a (.virt 1751) := by
  have c13839 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13840 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13841 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_208_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_12
  simp only [← c13839, ← c13840, ← c13841] at e_208_12
  have hr := e_208_12
  linear_combination hr

theorem publicBatchWrapper86_f3816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 55) = a (.wire 10 3) * a (.virt 1752) := by
  have c13842 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13843 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13844 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_208_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_13
  simp only [← c13842, ← c13843, ← c13844] at e_208_13
  have hr := e_208_13
  linear_combination hr

theorem publicBatchWrapper86_f3817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 59) = a (.wire 10 3) * a (.virt 1753) := by
  have c13845 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13846 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13847 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_208_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_14
  simp only [← c13845, ← c13846, ← c13847] at e_208_14
  have hr := e_208_14
  linear_combination hr

theorem publicBatchWrapper86_f3818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 63) = a (.wire 10 3) * a (.virt 1754) := by
  have c13848 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13849 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13850 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_208_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_15
  simp only [← c13848, ← c13849, ← c13850] at e_208_15
  have hr := e_208_15
  linear_combination hr

theorem publicBatchWrapper86_f3819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 67) = a (.wire 10 3) * a (.virt 1756) := by
  have c13851 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13852 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13853 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_208_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_16
  simp only [← c13851, ← c13852, ← c13853] at e_208_16
  have hr := e_208_16
  linear_combination hr

theorem publicBatchWrapper86_f3820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 71) = a (.wire 10 3) * a (.virt 1757) := by
  have c13854 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13855 := (publicBatchWrapper86_copies432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13856 := (publicBatchWrapper86_copies433 a h).1
  have e_208_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_17
  simp only [← c13854, ← c13855, ← c13856] at e_208_17
  have hr := e_208_17
  linear_combination hr

theorem publicBatchWrapper86_f3821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 75) = a (.wire 10 3) * a (.virt 1758) := by
  have c13857 := (publicBatchWrapper86_copies433 a h).2.1
  have c13858 := (publicBatchWrapper86_copies433 a h).2.2.1
  have c13859 := (publicBatchWrapper86_copies433 a h).2.2.2.1
  have e_208_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_18
  simp only [← c13857, ← c13858, ← c13859] at e_208_18
  have hr := e_208_18
  linear_combination hr

theorem publicBatchWrapper86_f3822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 208 79) = a (.wire 10 3) * a (.virt 1759) := by
  have c13860 := (publicBatchWrapper86_copies433 a h).2.2.2.2.1
  have c13861 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.1
  have c13862 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.1
  have e_208_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row208 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_208_19
  simp only [← c13860, ← c13861, ← c13862] at e_208_19
  have hr := e_208_19
  linear_combination hr

theorem publicBatchWrapper86_f3823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 3) = a (.wire 10 3) * a (.virt 1761) := by
  have c13863 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.1
  have c13864 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.1
  have c13865 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.1
  have e_209_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_0
  simp only [← c13863, ← c13864, ← c13865] at e_209_0
  have hr := e_209_0
  linear_combination hr

theorem publicBatchWrapper86_f3824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 7) = a (.wire 10 3) * a (.virt 1762) := by
  have c13866 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13867 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13868 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_209_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_1
  simp only [← c13866, ← c13867, ← c13868] at e_209_1
  have hr := e_209_1
  linear_combination hr

theorem publicBatchWrapper86_f3825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 11) = a (.wire 10 3) * a (.virt 1763) := by
  have c13869 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13870 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13871 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_209_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_2
  simp only [← c13869, ← c13870, ← c13871] at e_209_2
  have hr := e_209_2
  linear_combination hr

theorem publicBatchWrapper86_f3826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 15) = a (.wire 10 3) * a (.virt 1764) := by
  have c13872 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13873 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13874 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_209_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_3
  simp only [← c13872, ← c13873, ← c13874] at e_209_3
  have hr := e_209_3
  linear_combination hr

theorem publicBatchWrapper86_f3827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 19) = a (.wire 10 3) * a (.virt 1766) := by
  have c13875 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13876 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13877 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_209_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_4
  simp only [← c13875, ← c13876, ← c13877] at e_209_4
  have hr := e_209_4
  linear_combination hr

theorem publicBatchWrapper86_f3828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 23) = a (.wire 10 3) * a (.virt 1767) := by
  have c13878 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13879 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13880 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_209_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_5
  simp only [← c13878, ← c13879, ← c13880] at e_209_5
  have hr := e_209_5
  linear_combination hr

theorem publicBatchWrapper86_f3829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 27) = a (.wire 10 3) * a (.virt 1768) := by
  have c13881 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13882 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13883 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_209_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_6
  simp only [← c13881, ← c13882, ← c13883] at e_209_6
  have hr := e_209_6
  linear_combination hr

theorem publicBatchWrapper86_f3830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 31) = a (.wire 10 3) * a (.virt 1769) := by
  have c13884 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13885 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13886 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_209_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_7
  simp only [← c13884, ← c13885, ← c13886] at e_209_7
  have hr := e_209_7
  linear_combination hr

theorem publicBatchWrapper86_f3831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 35) = a (.wire 10 39) * a (.virt 1811) := by
  have c13887 := (publicBatchWrapper86_copies433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13888 := (publicBatchWrapper86_copies434 a h).1
  have c13889 := (publicBatchWrapper86_copies434 a h).2.1
  have e_209_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_8
  simp only [← c13887, ← c13888, ← c13889] at e_209_8
  have hr := e_209_8
  linear_combination hr

theorem publicBatchWrapper86_f3832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 39) = a (.wire 10 39) * a (.virt 1812) := by
  have c13890 := (publicBatchWrapper86_copies434 a h).2.2.1
  have c13891 := (publicBatchWrapper86_copies434 a h).2.2.2.1
  have c13892 := (publicBatchWrapper86_copies434 a h).2.2.2.2.1
  have e_209_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_9
  simp only [← c13890, ← c13891, ← c13892] at e_209_9
  have hr := e_209_9
  linear_combination hr

theorem publicBatchWrapper86_f3833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 43) = a (.wire 10 39) * a (.virt 1813) := by
  have c13893 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.1
  have c13894 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.1
  have c13895 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.1
  have e_209_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_10
  simp only [← c13893, ← c13894, ← c13895] at e_209_10
  have hr := e_209_10
  linear_combination hr

theorem publicBatchWrapper86_f3834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 47) = a (.wire 10 39) * a (.virt 1814) := by
  have c13896 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.1
  have c13897 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.1
  have c13898 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_209_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_11
  simp only [← c13896, ← c13897, ← c13898] at e_209_11
  have hr := e_209_11
  linear_combination hr

theorem publicBatchWrapper86_f3835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 51) = a (.wire 10 39) * a (.virt 1816) := by
  have c13899 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13900 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13901 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_209_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_12
  simp only [← c13899, ← c13900, ← c13901] at e_209_12
  have hr := e_209_12
  linear_combination hr

theorem publicBatchWrapper86_f3836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 55) = a (.wire 10 39) * a (.virt 1817) := by
  have c13902 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13903 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13904 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_209_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_13
  simp only [← c13902, ← c13903, ← c13904] at e_209_13
  have hr := e_209_13
  linear_combination hr

theorem publicBatchWrapper86_f3837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 59) = a (.wire 10 39) * a (.virt 1818) := by
  have c13905 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13906 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13907 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_209_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_14
  simp only [← c13905, ← c13906, ← c13907] at e_209_14
  have hr := e_209_14
  linear_combination hr

theorem publicBatchWrapper86_f3838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 63) = a (.wire 10 39) * a (.virt 1819) := by
  have c13908 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13909 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13910 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_209_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_15
  simp only [← c13908, ← c13909, ← c13910] at e_209_15
  have hr := e_209_15
  linear_combination hr

theorem publicBatchWrapper86_f3839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 67) = a (.wire 10 39) * a (.virt 1821) := by
  have c13911 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13912 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13913 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_209_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_16
  simp only [← c13911, ← c13912, ← c13913] at e_209_16
  have hr := e_209_16
  linear_combination hr

theorem publicBatchWrapper86_f3840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 71) = a (.wire 10 39) * a (.virt 1822) := by
  have c13914 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13915 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13916 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_209_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_17
  simp only [← c13914, ← c13915, ← c13916] at e_209_17
  have hr := e_209_17
  linear_combination hr

theorem publicBatchWrapper86_f3841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 75) = a (.wire 10 39) * a (.virt 1823) := by
  have c13917 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13918 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13919 := (publicBatchWrapper86_copies434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_209_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_18
  simp only [← c13917, ← c13918, ← c13919] at e_209_18
  have hr := e_209_18
  linear_combination hr

theorem publicBatchWrapper86_f3842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 209 79) = a (.wire 10 39) * a (.virt 1824) := by
  have c13920 := (publicBatchWrapper86_copies435 a h).1
  have c13921 := (publicBatchWrapper86_copies435 a h).2.1
  have c13922 := (publicBatchWrapper86_copies435 a h).2.2.1
  have e_209_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row209 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_209_19
  simp only [← c13920, ← c13921, ← c13922] at e_209_19
  have hr := e_209_19
  linear_combination hr

theorem publicBatchWrapper86_f3843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 3) = a (.wire 10 39) * a (.virt 1826) := by
  have c13923 := (publicBatchWrapper86_copies435 a h).2.2.2.1
  have c13924 := (publicBatchWrapper86_copies435 a h).2.2.2.2.1
  have c13925 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.1
  have e_210_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_0
  simp only [← c13923, ← c13924, ← c13925] at e_210_0
  have hr := e_210_0
  linear_combination hr

theorem publicBatchWrapper86_f3844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 7) = a (.wire 10 39) * a (.virt 1827) := by
  have c13926 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.1
  have c13927 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.1
  have c13928 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.1
  have e_210_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_1
  simp only [← c13926, ← c13927, ← c13928] at e_210_1
  have hr := e_210_1
  linear_combination hr

theorem publicBatchWrapper86_f3845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 11) = a (.wire 10 39) * a (.virt 1828) := by
  have c13929 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.1
  have c13930 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13931 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_210_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_2
  simp only [← c13929, ← c13930, ← c13931] at e_210_2
  have hr := e_210_2
  linear_combination hr

theorem publicBatchWrapper86_f3846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 15) = a (.wire 10 39) * a (.virt 1829) := by
  have c13932 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13933 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13934 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_210_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_3
  simp only [← c13932, ← c13933, ← c13934] at e_210_3
  have hr := e_210_3
  linear_combination hr

theorem publicBatchWrapper86_f3847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 19) = a (.wire 10 39) * a (.virt 1831) := by
  have c13935 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13936 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13937 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_210_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_4
  simp only [← c13935, ← c13936, ← c13937] at e_210_4
  have hr := e_210_4
  linear_combination hr

theorem publicBatchWrapper86_f3848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 23) = a (.wire 10 39) * a (.virt 1832) := by
  have c13938 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13939 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13940 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_210_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_5
  simp only [← c13938, ← c13939, ← c13940] at e_210_5
  have hr := e_210_5
  linear_combination hr

theorem publicBatchWrapper86_f3849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 27) = a (.wire 10 39) * a (.virt 1833) := by
  have c13941 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13942 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13943 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_210_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_6
  simp only [← c13941, ← c13942, ← c13943] at e_210_6
  have hr := e_210_6
  linear_combination hr

theorem publicBatchWrapper86_f3850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 31) = a (.wire 10 39) * a (.virt 1834) := by
  have c13944 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13945 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13946 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_210_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_7
  simp only [← c13944, ← c13945, ← c13946] at e_210_7
  have hr := e_210_7
  linear_combination hr

theorem publicBatchWrapper86_f3851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 35) = a (.wire 10 39) * a (.virt 1836) := by
  have c13947 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13948 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13949 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_210_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_8
  simp only [← c13947, ← c13948, ← c13949] at e_210_8
  have hr := e_210_8
  linear_combination hr

theorem publicBatchWrapper86_f3852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 39) = a (.wire 10 39) * a (.virt 1837) := by
  have c13950 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13951 := (publicBatchWrapper86_copies435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13952 := (publicBatchWrapper86_copies436 a h).1
  have e_210_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_9
  simp only [← c13950, ← c13951, ← c13952] at e_210_9
  have hr := e_210_9
  linear_combination hr

theorem publicBatchWrapper86_f3853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 43) = a (.wire 10 39) * a (.virt 1838) := by
  have c13953 := (publicBatchWrapper86_copies436 a h).2.1
  have c13954 := (publicBatchWrapper86_copies436 a h).2.2.1
  have c13955 := (publicBatchWrapper86_copies436 a h).2.2.2.1
  have e_210_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_10
  simp only [← c13953, ← c13954, ← c13955] at e_210_10
  have hr := e_210_10
  linear_combination hr

theorem publicBatchWrapper86_f3854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 47) = a (.wire 10 39) * a (.virt 1839) := by
  have c13956 := (publicBatchWrapper86_copies436 a h).2.2.2.2.1
  have c13957 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.1
  have c13958 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.1
  have e_210_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_11
  simp only [← c13956, ← c13957, ← c13958] at e_210_11
  have hr := e_210_11
  linear_combination hr

theorem publicBatchWrapper86_f3855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 51) = a (.wire 10 39) * a (.virt 1841) := by
  have c13959 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.1
  have c13960 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.1
  have c13961 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.1
  have e_210_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_12
  simp only [← c13959, ← c13960, ← c13961] at e_210_12
  have hr := e_210_12
  linear_combination hr

theorem publicBatchWrapper86_f3856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 55) = a (.wire 10 39) * a (.virt 1842) := by
  have c13962 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.1
  have c13963 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13964 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_210_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_13
  simp only [← c13962, ← c13963, ← c13964] at e_210_13
  have hr := e_210_13
  linear_combination hr

theorem publicBatchWrapper86_f3857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 59) = a (.wire 10 39) * a (.virt 1843) := by
  have c13965 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13966 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13967 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_210_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_14
  simp only [← c13965, ← c13966, ← c13967] at e_210_14
  have hr := e_210_14
  linear_combination hr

theorem publicBatchWrapper86_f3858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 63) = a (.wire 10 39) * a (.virt 1844) := by
  have c13968 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13969 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13970 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_210_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_15
  simp only [← c13968, ← c13969, ← c13970] at e_210_15
  have hr := e_210_15
  linear_combination hr

theorem publicBatchWrapper86_f3859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 67) = a (.wire 10 39) * a (.virt 1846) := by
  have c13971 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13972 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13973 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_210_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_16
  simp only [← c13971, ← c13972, ← c13973] at e_210_16
  have hr := e_210_16
  linear_combination hr

theorem publicBatchWrapper86_f3860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 71) = a (.wire 10 39) * a (.virt 1847) := by
  have c13974 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13975 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13976 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_210_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_17
  simp only [← c13974, ← c13975, ← c13976] at e_210_17
  have hr := e_210_17
  linear_combination hr

theorem publicBatchWrapper86_f3861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 75) = a (.wire 10 39) * a (.virt 1848) := by
  have c13977 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13978 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13979 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_210_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_18
  simp only [← c13977, ← c13978, ← c13979] at e_210_18
  have hr := e_210_18
  linear_combination hr

theorem publicBatchWrapper86_f3862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 210 79) = a (.wire 10 39) * a (.virt 1849) := by
  have c13980 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13981 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13982 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_210_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row210 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_210_19
  simp only [← c13980, ← c13981, ← c13982] at e_210_19
  have hr := e_210_19
  linear_combination hr

theorem publicBatchWrapper86_f3863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 3) = a (.wire 10 39) * a (.virt 1851) := by
  have c13983 := (publicBatchWrapper86_copies436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c13984 := (publicBatchWrapper86_copies437 a h).1
  have c13985 := (publicBatchWrapper86_copies437 a h).2.1
  have e_211_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_0
  simp only [← c13983, ← c13984, ← c13985] at e_211_0
  have hr := e_211_0
  linear_combination hr

theorem publicBatchWrapper86_f3864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 7) = a (.wire 10 39) * a (.virt 1852) := by
  have c13986 := (publicBatchWrapper86_copies437 a h).2.2.1
  have c13987 := (publicBatchWrapper86_copies437 a h).2.2.2.1
  have c13988 := (publicBatchWrapper86_copies437 a h).2.2.2.2.1
  have e_211_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_1
  simp only [← c13986, ← c13987, ← c13988] at e_211_1
  have hr := e_211_1
  linear_combination hr

theorem publicBatchWrapper86_f3865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 11) = a (.wire 10 39) * a (.virt 1853) := by
  have c13989 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.1
  have c13990 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.1
  have c13991 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.1
  have e_211_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_2
  simp only [← c13989, ← c13990, ← c13991] at e_211_2
  have hr := e_211_2
  linear_combination hr

theorem publicBatchWrapper86_f3866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 15) = a (.wire 10 39) * a (.virt 1854) := by
  have c13992 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.1
  have c13993 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.1
  have c13994 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_211_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_3
  simp only [← c13992, ← c13993, ← c13994] at e_211_3
  have hr := e_211_3
  linear_combination hr

theorem publicBatchWrapper86_f3867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 19) = a (.wire 10 39) * a (.virt 1856) := by
  have c13995 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c13996 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13997 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_211_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_4
  simp only [← c13995, ← c13996, ← c13997] at e_211_4
  have hr := e_211_4
  linear_combination hr

theorem publicBatchWrapper86_f3868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 23) = a (.wire 10 39) * a (.virt 1857) := by
  have c13998 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13999 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14000 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_211_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_5
  simp only [← c13998, ← c13999, ← c14000] at e_211_5
  have hr := e_211_5
  linear_combination hr

theorem publicBatchWrapper86_f3869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 27) = a (.wire 10 39) * a (.virt 1858) := by
  have c14001 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14002 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14003 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_211_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_6
  simp only [← c14001, ← c14002, ← c14003] at e_211_6
  have hr := e_211_6
  linear_combination hr

theorem publicBatchWrapper86_f3870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 31) = a (.wire 10 39) * a (.virt 1859) := by
  have c14004 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14005 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14006 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_211_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_7
  simp only [← c14004, ← c14005, ← c14006] at e_211_7
  have hr := e_211_7
  linear_combination hr

theorem publicBatchWrapper86_f3871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 35) = a (.wire 10 39) * a (.virt 1861) := by
  have c14007 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14008 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14009 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_211_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_8
  simp only [← c14007, ← c14008, ← c14009] at e_211_8
  have hr := e_211_8
  linear_combination hr

theorem publicBatchWrapper86_f3872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 39) = a (.wire 10 39) * a (.virt 1862) := by
  have c14010 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14011 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14012 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_211_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_9
  simp only [← c14010, ← c14011, ← c14012] at e_211_9
  have hr := e_211_9
  linear_combination hr

theorem publicBatchWrapper86_f3873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 43) = a (.wire 10 39) * a (.virt 1863) := by
  have c14013 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14014 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14015 := (publicBatchWrapper86_copies437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_211_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_10
  simp only [← c14013, ← c14014, ← c14015] at e_211_10
  have hr := e_211_10
  linear_combination hr

theorem publicBatchWrapper86_f3874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 47) = a (.wire 10 39) * a (.virt 1864) := by
  have c14016 := (publicBatchWrapper86_copies438 a h).1
  have c14017 := (publicBatchWrapper86_copies438 a h).2.1
  have c14018 := (publicBatchWrapper86_copies438 a h).2.2.1
  have e_211_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_11
  simp only [← c14016, ← c14017, ← c14018] at e_211_11
  have hr := e_211_11
  linear_combination hr

theorem publicBatchWrapper86_f3875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 51) = a (.wire 10 39) * a (.virt 1866) := by
  have c14019 := (publicBatchWrapper86_copies438 a h).2.2.2.1
  have c14020 := (publicBatchWrapper86_copies438 a h).2.2.2.2.1
  have c14021 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.1
  have e_211_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_12
  simp only [← c14019, ← c14020, ← c14021] at e_211_12
  have hr := e_211_12
  linear_combination hr

theorem publicBatchWrapper86_f3876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 55) = a (.wire 10 39) * a (.virt 1867) := by
  have c14022 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.1
  have c14023 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.1
  have c14024 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.1
  have e_211_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_13
  simp only [← c14022, ← c14023, ← c14024] at e_211_13
  have hr := e_211_13
  linear_combination hr

theorem publicBatchWrapper86_f3877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 59) = a (.wire 10 39) * a (.virt 1868) := by
  have c14025 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.1
  have c14026 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14027 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_211_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_14
  simp only [← c14025, ← c14026, ← c14027] at e_211_14
  have hr := e_211_14
  linear_combination hr

theorem publicBatchWrapper86_f3878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 63) = a (.wire 10 39) * a (.virt 1869) := by
  have c14028 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14029 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14030 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_211_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_15
  simp only [← c14028, ← c14029, ← c14030] at e_211_15
  have hr := e_211_15
  linear_combination hr

theorem publicBatchWrapper86_f3879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 67) = a (.wire 10 39) * a (.virt 1871) := by
  have c14031 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14032 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14033 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_211_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_16
  simp only [← c14031, ← c14032, ← c14033] at e_211_16
  have hr := e_211_16
  linear_combination hr

theorem publicBatchWrapper86_f3880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 71) = a (.wire 10 39) * a (.virt 1872) := by
  have c14034 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14035 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14036 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_211_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_17
  simp only [← c14034, ← c14035, ← c14036] at e_211_17
  have hr := e_211_17
  linear_combination hr

theorem publicBatchWrapper86_f3881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 75) = a (.wire 10 39) * a (.virt 1873) := by
  have c14037 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14038 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14039 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_211_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_18
  simp only [← c14037, ← c14038, ← c14039] at e_211_18
  have hr := e_211_18
  linear_combination hr

theorem publicBatchWrapper86_f3882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 211 79) = a (.wire 10 39) * a (.virt 1874) := by
  have c14040 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14041 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14042 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_211_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row211 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_211_19
  simp only [← c14040, ← c14041, ← c14042] at e_211_19
  have hr := e_211_19
  linear_combination hr

theorem publicBatchWrapper86_f3883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 3) = a (.wire 10 39) * a (.virt 1876) := by
  have c14043 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14044 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14045 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_212_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_0
  simp only [← c14043, ← c14044, ← c14045] at e_212_0
  have hr := e_212_0
  linear_combination hr

theorem publicBatchWrapper86_f3884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 7) = a (.wire 10 39) * a (.virt 1877) := by
  have c14046 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14047 := (publicBatchWrapper86_copies438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14048 := (publicBatchWrapper86_copies439 a h).1
  have e_212_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_1
  simp only [← c14046, ← c14047, ← c14048] at e_212_1
  have hr := e_212_1
  linear_combination hr

theorem publicBatchWrapper86_f3885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 11) = a (.wire 10 39) * a (.virt 1878) := by
  have c14049 := (publicBatchWrapper86_copies439 a h).2.1
  have c14050 := (publicBatchWrapper86_copies439 a h).2.2.1
  have c14051 := (publicBatchWrapper86_copies439 a h).2.2.2.1
  have e_212_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_2
  simp only [← c14049, ← c14050, ← c14051] at e_212_2
  have hr := e_212_2
  linear_combination hr

theorem publicBatchWrapper86_f3886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 15) = a (.wire 10 39) * a (.virt 1879) := by
  have c14052 := (publicBatchWrapper86_copies439 a h).2.2.2.2.1
  have c14053 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.1
  have c14054 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.1
  have e_212_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_3
  simp only [← c14052, ← c14053, ← c14054] at e_212_3
  have hr := e_212_3
  linear_combination hr

theorem publicBatchWrapper86_f3887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 19) = a (.wire 10 39) * a (.virt 1881) := by
  have c14055 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.1
  have c14056 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.1
  have c14057 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.1
  have e_212_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_4
  simp only [← c14055, ← c14056, ← c14057] at e_212_4
  have hr := e_212_4
  linear_combination hr

theorem publicBatchWrapper86_f3888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 23) = a (.wire 10 39) * a (.virt 1882) := by
  have c14058 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14059 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14060 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_212_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_5
  simp only [← c14058, ← c14059, ← c14060] at e_212_5
  have hr := e_212_5
  linear_combination hr

theorem publicBatchWrapper86_f3889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 27) = a (.wire 10 39) * a (.virt 1883) := by
  have c14061 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14062 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14063 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_212_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_6
  simp only [← c14061, ← c14062, ← c14063] at e_212_6
  have hr := e_212_6
  linear_combination hr

theorem publicBatchWrapper86_f3890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 31) = a (.wire 10 39) * a (.virt 1884) := by
  have c14064 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14065 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14066 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_212_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_7
  simp only [← c14064, ← c14065, ← c14066] at e_212_7
  have hr := e_212_7
  linear_combination hr

theorem publicBatchWrapper86_f3891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 35) = a (.wire 10 39) * a (.virt 1886) := by
  have c14067 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14068 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14069 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_212_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_8
  simp only [← c14067, ← c14068, ← c14069] at e_212_8
  have hr := e_212_8
  linear_combination hr

theorem publicBatchWrapper86_f3892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 39) = a (.wire 10 39) * a (.virt 1887) := by
  have c14070 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14071 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14072 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_212_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_9
  simp only [← c14070, ← c14071, ← c14072] at e_212_9
  have hr := e_212_9
  linear_combination hr

theorem publicBatchWrapper86_f3893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 43) = a (.wire 10 39) * a (.virt 1888) := by
  have c14073 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14074 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14075 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_212_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_10
  simp only [← c14073, ← c14074, ← c14075] at e_212_10
  have hr := e_212_10
  linear_combination hr

theorem publicBatchWrapper86_f3894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 47) = a (.wire 10 39) * a (.virt 1889) := by
  have c14076 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14077 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14078 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_212_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_11
  simp only [← c14076, ← c14077, ← c14078] at e_212_11
  have hr := e_212_11
  linear_combination hr

theorem publicBatchWrapper86_f3895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 51) = a (.wire 10 39) * a (.virt 1891) := by
  have c14079 := (publicBatchWrapper86_copies439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14080 := (publicBatchWrapper86_copies440 a h).1
  have c14081 := (publicBatchWrapper86_copies440 a h).2.1
  have e_212_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_12
  simp only [← c14079, ← c14080, ← c14081] at e_212_12
  have hr := e_212_12
  linear_combination hr

theorem publicBatchWrapper86_f3896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 55) = a (.wire 10 39) * a (.virt 1892) := by
  have c14082 := (publicBatchWrapper86_copies440 a h).2.2.1
  have c14083 := (publicBatchWrapper86_copies440 a h).2.2.2.1
  have c14084 := (publicBatchWrapper86_copies440 a h).2.2.2.2.1
  have e_212_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_13
  simp only [← c14082, ← c14083, ← c14084] at e_212_13
  have hr := e_212_13
  linear_combination hr

theorem publicBatchWrapper86_f3897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 59) = a (.wire 10 39) * a (.virt 1893) := by
  have c14085 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.1
  have c14086 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.1
  have c14087 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.1
  have e_212_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_14
  simp only [← c14085, ← c14086, ← c14087] at e_212_14
  have hr := e_212_14
  linear_combination hr

theorem publicBatchWrapper86_f3898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 63) = a (.wire 10 39) * a (.virt 1894) := by
  have c14088 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.1
  have c14089 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.1
  have c14090 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_212_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_15
  simp only [← c14088, ← c14089, ← c14090] at e_212_15
  have hr := e_212_15
  linear_combination hr

theorem publicBatchWrapper86_f3899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 67) = a (.wire 10 39) * a (.virt 1896) := by
  have c14091 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14092 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14093 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_212_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_16
  simp only [← c14091, ← c14092, ← c14093] at e_212_16
  have hr := e_212_16
  linear_combination hr

theorem publicBatchWrapper86_f3900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 71) = a (.wire 10 39) * a (.virt 1897) := by
  have c14094 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14095 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14096 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_212_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_17
  simp only [← c14094, ← c14095, ← c14096] at e_212_17
  have hr := e_212_17
  linear_combination hr

theorem publicBatchWrapper86_f3901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 75) = a (.wire 10 39) * a (.virt 1898) := by
  have c14097 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14098 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14099 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_212_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_18
  simp only [← c14097, ← c14098, ← c14099] at e_212_18
  have hr := e_212_18
  linear_combination hr

theorem publicBatchWrapper86_f3902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 212 79) = a (.wire 10 39) * a (.virt 1899) := by
  have c14100 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14101 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14102 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_212_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row212 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_212_19
  simp only [← c14100, ← c14101, ← c14102] at e_212_19
  have hr := e_212_19
  linear_combination hr

theorem publicBatchWrapper86_f3903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 3) = a (.wire 10 39) * a (.virt 1901) := by
  have c14103 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14104 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14105 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_213_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_0
  simp only [← c14103, ← c14104, ← c14105] at e_213_0
  have hr := e_213_0
  linear_combination hr

theorem publicBatchWrapper86_f3904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 7) = a (.wire 10 39) * a (.virt 1902) := by
  have c14106 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14107 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14108 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_213_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_1
  simp only [← c14106, ← c14107, ← c14108] at e_213_1
  have hr := e_213_1
  linear_combination hr

theorem publicBatchWrapper86_f3905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 11) = a (.wire 10 39) * a (.virt 1903) := by
  have c14109 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14110 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14111 := (publicBatchWrapper86_copies440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_213_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_2
  simp only [← c14109, ← c14110, ← c14111] at e_213_2
  have hr := e_213_2
  linear_combination hr

theorem publicBatchWrapper86_f3906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 15) = a (.wire 10 39) * a (.virt 1904) := by
  have c14112 := (publicBatchWrapper86_copies441 a h).1
  have c14113 := (publicBatchWrapper86_copies441 a h).2.1
  have c14114 := (publicBatchWrapper86_copies441 a h).2.2.1
  have e_213_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_3
  simp only [← c14112, ← c14113, ← c14114] at e_213_3
  have hr := e_213_3
  linear_combination hr

theorem publicBatchWrapper86_f3907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 19) = a (.wire 10 39) * a (.virt 1906) := by
  have c14115 := (publicBatchWrapper86_copies441 a h).2.2.2.1
  have c14116 := (publicBatchWrapper86_copies441 a h).2.2.2.2.1
  have c14117 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.1
  have e_213_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_4
  simp only [← c14115, ← c14116, ← c14117] at e_213_4
  have hr := e_213_4
  linear_combination hr

theorem publicBatchWrapper86_f3908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 23) = a (.wire 10 39) * a (.virt 1907) := by
  have c14118 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.1
  have c14119 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.1
  have c14120 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.1
  have e_213_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_5
  simp only [← c14118, ← c14119, ← c14120] at e_213_5
  have hr := e_213_5
  linear_combination hr

theorem publicBatchWrapper86_f3909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 27) = a (.wire 10 39) * a (.virt 1908) := by
  have c14121 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.1
  have c14122 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14123 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_213_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_6
  simp only [← c14121, ← c14122, ← c14123] at e_213_6
  have hr := e_213_6
  linear_combination hr

theorem publicBatchWrapper86_f3910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 31) = a (.wire 10 39) * a (.virt 1909) := by
  have c14124 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14125 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14126 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_213_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_7
  simp only [← c14124, ← c14125, ← c14126] at e_213_7
  have hr := e_213_7
  linear_combination hr

theorem publicBatchWrapper86_f3911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 35) = a (.wire 10 39) * a (.virt 1911) := by
  have c14127 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14128 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14129 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_213_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_8
  simp only [← c14127, ← c14128, ← c14129] at e_213_8
  have hr := e_213_8
  linear_combination hr

theorem publicBatchWrapper86_f3912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 39) = a (.wire 10 39) * a (.virt 1912) := by
  have c14130 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14131 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14132 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_213_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_9
  simp only [← c14130, ← c14131, ← c14132] at e_213_9
  have hr := e_213_9
  linear_combination hr

theorem publicBatchWrapper86_f3913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 43) = a (.wire 10 39) * a (.virt 1913) := by
  have c14133 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14134 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14135 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_213_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_10
  simp only [← c14133, ← c14134, ← c14135] at e_213_10
  have hr := e_213_10
  linear_combination hr

theorem publicBatchWrapper86_f3914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 47) = a (.wire 10 39) * a (.virt 1914) := by
  have c14136 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14137 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14138 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_213_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_11
  simp only [← c14136, ← c14137, ← c14138] at e_213_11
  have hr := e_213_11
  linear_combination hr

theorem publicBatchWrapper86_f3915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 51) = a (.wire 10 39) * a (.virt 1916) := by
  have c14139 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14140 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14141 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_213_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_12
  simp only [← c14139, ← c14140, ← c14141] at e_213_12
  have hr := e_213_12
  linear_combination hr

theorem publicBatchWrapper86_f3916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 55) = a (.wire 10 39) * a (.virt 1917) := by
  have c14142 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14143 := (publicBatchWrapper86_copies441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14144 := (publicBatchWrapper86_copies442 a h).1
  have e_213_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_13
  simp only [← c14142, ← c14143, ← c14144] at e_213_13
  have hr := e_213_13
  linear_combination hr

theorem publicBatchWrapper86_f3917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 59) = a (.wire 10 39) * a (.virt 1918) := by
  have c14145 := (publicBatchWrapper86_copies442 a h).2.1
  have c14146 := (publicBatchWrapper86_copies442 a h).2.2.1
  have c14147 := (publicBatchWrapper86_copies442 a h).2.2.2.1
  have e_213_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_14
  simp only [← c14145, ← c14146, ← c14147] at e_213_14
  have hr := e_213_14
  linear_combination hr

theorem publicBatchWrapper86_f3918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 63) = a (.wire 10 39) * a (.virt 1919) := by
  have c14148 := (publicBatchWrapper86_copies442 a h).2.2.2.2.1
  have c14149 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.1
  have c14150 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.1
  have e_213_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_15
  simp only [← c14148, ← c14149, ← c14150] at e_213_15
  have hr := e_213_15
  linear_combination hr

theorem publicBatchWrapper86_f3919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 67) = a (.wire 10 39) * a (.virt 1921) := by
  have c14151 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.1
  have c14152 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.1
  have c14153 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.1
  have e_213_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_16
  simp only [← c14151, ← c14152, ← c14153] at e_213_16
  have hr := e_213_16
  linear_combination hr

theorem publicBatchWrapper86_f3920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 71) = a (.wire 10 39) * a (.virt 1922) := by
  have c14154 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14155 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14156 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_213_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_17
  simp only [← c14154, ← c14155, ← c14156] at e_213_17
  have hr := e_213_17
  linear_combination hr

theorem publicBatchWrapper86_f3921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 75) = a (.wire 10 39) * a (.virt 1923) := by
  have c14157 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14158 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14159 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_213_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_18
  simp only [← c14157, ← c14158, ← c14159] at e_213_18
  have hr := e_213_18
  linear_combination hr

theorem publicBatchWrapper86_f3922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 213 79) = a (.wire 10 39) * a (.virt 1924) := by
  have c14160 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14161 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14162 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_213_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row213 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_213_19
  simp only [← c14160, ← c14161, ← c14162] at e_213_19
  have hr := e_213_19
  linear_combination hr

theorem publicBatchWrapper86_f3923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 3) = a (.wire 10 39) * a (.virt 1926) := by
  have c14163 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14164 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14165 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_214_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_0
  simp only [← c14163, ← c14164, ← c14165] at e_214_0
  have hr := e_214_0
  linear_combination hr

theorem publicBatchWrapper86_f3924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 7) = a (.wire 10 39) * a (.virt 1927) := by
  have c14166 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14167 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14168 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_214_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_1
  simp only [← c14166, ← c14167, ← c14168] at e_214_1
  have hr := e_214_1
  linear_combination hr

theorem publicBatchWrapper86_f3925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 11) = a (.wire 10 39) * a (.virt 1928) := by
  have c14169 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14170 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14171 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_214_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_2
  simp only [← c14169, ← c14170, ← c14171] at e_214_2
  have hr := e_214_2
  linear_combination hr

theorem publicBatchWrapper86_f3926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 15) = a (.wire 10 39) * a (.virt 1929) := by
  have c14172 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14173 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14174 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_214_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_3
  simp only [← c14172, ← c14173, ← c14174] at e_214_3
  have hr := e_214_3
  linear_combination hr

theorem publicBatchWrapper86_f3927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 19) = a (.wire 10 39) * a (.virt 1931) := by
  have c14175 := (publicBatchWrapper86_copies442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14176 := (publicBatchWrapper86_copies443 a h).1
  have c14177 := (publicBatchWrapper86_copies443 a h).2.1
  have e_214_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_4
  simp only [← c14175, ← c14176, ← c14177] at e_214_4
  have hr := e_214_4
  linear_combination hr

theorem publicBatchWrapper86_f3928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 23) = a (.wire 10 39) * a (.virt 1932) := by
  have c14178 := (publicBatchWrapper86_copies443 a h).2.2.1
  have c14179 := (publicBatchWrapper86_copies443 a h).2.2.2.1
  have c14180 := (publicBatchWrapper86_copies443 a h).2.2.2.2.1
  have e_214_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_5
  simp only [← c14178, ← c14179, ← c14180] at e_214_5
  have hr := e_214_5
  linear_combination hr

theorem publicBatchWrapper86_f3929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 27) = a (.wire 10 39) * a (.virt 1933) := by
  have c14181 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.1
  have c14182 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.1
  have c14183 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.1
  have e_214_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_6
  simp only [← c14181, ← c14182, ← c14183] at e_214_6
  have hr := e_214_6
  linear_combination hr

theorem publicBatchWrapper86_f3930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 31) = a (.wire 10 39) * a (.virt 1934) := by
  have c14184 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.1
  have c14185 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.1
  have c14186 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_214_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_7
  simp only [← c14184, ← c14185, ← c14186] at e_214_7
  have hr := e_214_7
  linear_combination hr

theorem publicBatchWrapper86_f3931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 35) = a (.wire 10 39) * a (.virt 1936) := by
  have c14187 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14188 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14189 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_214_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_8
  simp only [← c14187, ← c14188, ← c14189] at e_214_8
  have hr := e_214_8
  linear_combination hr

theorem publicBatchWrapper86_f3932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 39) = a (.wire 10 39) * a (.virt 1937) := by
  have c14190 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14191 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14192 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_214_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_9
  simp only [← c14190, ← c14191, ← c14192] at e_214_9
  have hr := e_214_9
  linear_combination hr

theorem publicBatchWrapper86_f3933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 43) = a (.wire 10 39) * a (.virt 1938) := by
  have c14193 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14194 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14195 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_214_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_10
  simp only [← c14193, ← c14194, ← c14195] at e_214_10
  have hr := e_214_10
  linear_combination hr

theorem publicBatchWrapper86_f3934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 47) = a (.wire 10 39) * a (.virt 1939) := by
  have c14196 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14197 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14198 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_214_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_11
  simp only [← c14196, ← c14197, ← c14198] at e_214_11
  have hr := e_214_11
  linear_combination hr

theorem publicBatchWrapper86_f3935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 51) = a (.wire 10 39) * a (.virt 1941) := by
  have c14199 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14200 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14201 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_214_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_12
  simp only [← c14199, ← c14200, ← c14201] at e_214_12
  have hr := e_214_12
  linear_combination hr

theorem publicBatchWrapper86_f3936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 55) = a (.wire 10 39) * a (.virt 1942) := by
  have c14202 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14203 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14204 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_214_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_13
  simp only [← c14202, ← c14203, ← c14204] at e_214_13
  have hr := e_214_13
  linear_combination hr

theorem publicBatchWrapper86_f3937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 59) = a (.wire 10 39) * a (.virt 1943) := by
  have c14205 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14206 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14207 := (publicBatchWrapper86_copies443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_214_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_14
  simp only [← c14205, ← c14206, ← c14207] at e_214_14
  have hr := e_214_14
  linear_combination hr

theorem publicBatchWrapper86_f3938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 63) = a (.wire 10 39) * a (.virt 1944) := by
  have c14208 := (publicBatchWrapper86_copies444 a h).1
  have c14209 := (publicBatchWrapper86_copies444 a h).2.1
  have c14210 := (publicBatchWrapper86_copies444 a h).2.2.1
  have e_214_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_15
  simp only [← c14208, ← c14209, ← c14210] at e_214_15
  have hr := e_214_15
  linear_combination hr

theorem publicBatchWrapper86_f3939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 67) = a (.wire 10 39) * a (.virt 1946) := by
  have c14211 := (publicBatchWrapper86_copies444 a h).2.2.2.1
  have c14212 := (publicBatchWrapper86_copies444 a h).2.2.2.2.1
  have c14213 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.1
  have e_214_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_16
  simp only [← c14211, ← c14212, ← c14213] at e_214_16
  have hr := e_214_16
  linear_combination hr

theorem publicBatchWrapper86_f3940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 71) = a (.wire 10 39) * a (.virt 1947) := by
  have c14214 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.1
  have c14215 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.1
  have c14216 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.1
  have e_214_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_17
  simp only [← c14214, ← c14215, ← c14216] at e_214_17
  have hr := e_214_17
  linear_combination hr

theorem publicBatchWrapper86_f3941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 75) = a (.wire 10 39) * a (.virt 1948) := by
  have c14217 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.1
  have c14218 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14219 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_214_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_18
  simp only [← c14217, ← c14218, ← c14219] at e_214_18
  have hr := e_214_18
  linear_combination hr

theorem publicBatchWrapper86_f3942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 214 79) = a (.wire 10 39) * a (.virt 1949) := by
  have c14220 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14221 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14222 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_214_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row214 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_214_19
  simp only [← c14220, ← c14221, ← c14222] at e_214_19
  have hr := e_214_19
  linear_combination hr

theorem publicBatchWrapper86_f3943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 3) = a (.wire 10 39) * a (.virt 1951) := by
  have c14223 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14224 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14225 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_215_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_0
  simp only [← c14223, ← c14224, ← c14225] at e_215_0
  have hr := e_215_0
  linear_combination hr

theorem publicBatchWrapper86_f3944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 7) = a (.wire 10 39) * a (.virt 1952) := by
  have c14226 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14227 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14228 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_215_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_1
  simp only [← c14226, ← c14227, ← c14228] at e_215_1
  have hr := e_215_1
  linear_combination hr

theorem publicBatchWrapper86_f3945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 11) = a (.wire 10 39) * a (.virt 1953) := by
  have c14229 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14230 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14231 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_215_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_2
  simp only [← c14229, ← c14230, ← c14231] at e_215_2
  have hr := e_215_2
  linear_combination hr

theorem publicBatchWrapper86_f3946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 15) = a (.wire 10 39) * a (.virt 1954) := by
  have c14232 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14233 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14234 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_215_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_3
  simp only [← c14232, ← c14233, ← c14234] at e_215_3
  have hr := e_215_3
  linear_combination hr

theorem publicBatchWrapper86_f3947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 19) = a (.wire 10 39) * a (.virt 1956) := by
  have c14235 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14236 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14237 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_215_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_4
  simp only [← c14235, ← c14236, ← c14237] at e_215_4
  have hr := e_215_4
  linear_combination hr

theorem publicBatchWrapper86_f3948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 23) = a (.wire 10 39) * a (.virt 1957) := by
  have c14238 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14239 := (publicBatchWrapper86_copies444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14240 := (publicBatchWrapper86_copies445 a h).1
  have e_215_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_5
  simp only [← c14238, ← c14239, ← c14240] at e_215_5
  have hr := e_215_5
  linear_combination hr

theorem publicBatchWrapper86_f3949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 27) = a (.wire 10 39) * a (.virt 1958) := by
  have c14241 := (publicBatchWrapper86_copies445 a h).2.1
  have c14242 := (publicBatchWrapper86_copies445 a h).2.2.1
  have c14243 := (publicBatchWrapper86_copies445 a h).2.2.2.1
  have e_215_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_6
  simp only [← c14241, ← c14242, ← c14243] at e_215_6
  have hr := e_215_6
  linear_combination hr

theorem publicBatchWrapper86_f3950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 31) = a (.wire 10 39) * a (.virt 1959) := by
  have c14244 := (publicBatchWrapper86_copies445 a h).2.2.2.2.1
  have c14245 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.1
  have c14246 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.1
  have e_215_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_7
  simp only [← c14244, ← c14245, ← c14246] at e_215_7
  have hr := e_215_7
  linear_combination hr

theorem publicBatchWrapper86_f3951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 35) = a (.wire 10 39) * a (.virt 1961) := by
  have c14247 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.1
  have c14248 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.1
  have c14249 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.1
  have e_215_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_8
  simp only [← c14247, ← c14248, ← c14249] at e_215_8
  have hr := e_215_8
  linear_combination hr

theorem publicBatchWrapper86_f3952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 39) = a (.wire 10 39) * a (.virt 1962) := by
  have c14250 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14251 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14252 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_215_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_9
  simp only [← c14250, ← c14251, ← c14252] at e_215_9
  have hr := e_215_9
  linear_combination hr

theorem publicBatchWrapper86_f3953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 43) = a (.wire 10 39) * a (.virt 1963) := by
  have c14253 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14254 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14255 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_215_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_10
  simp only [← c14253, ← c14254, ← c14255] at e_215_10
  have hr := e_215_10
  linear_combination hr

theorem publicBatchWrapper86_f3954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 47) = a (.wire 10 39) * a (.virt 1964) := by
  have c14256 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14257 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14258 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_215_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_11
  simp only [← c14256, ← c14257, ← c14258] at e_215_11
  have hr := e_215_11
  linear_combination hr

theorem publicBatchWrapper86_f3955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 51) = a (.wire 10 39) * a (.virt 1966) := by
  have c14259 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14260 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14261 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_215_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_12
  simp only [← c14259, ← c14260, ← c14261] at e_215_12
  have hr := e_215_12
  linear_combination hr

theorem publicBatchWrapper86_f3956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 55) = a (.wire 10 39) * a (.virt 1967) := by
  have c14262 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14263 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14264 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_215_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_13
  simp only [← c14262, ← c14263, ← c14264] at e_215_13
  have hr := e_215_13
  linear_combination hr

theorem publicBatchWrapper86_f3957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 59) = a (.wire 10 39) * a (.virt 1968) := by
  have c14265 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14266 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14267 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_215_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_14
  simp only [← c14265, ← c14266, ← c14267] at e_215_14
  have hr := e_215_14
  linear_combination hr

theorem publicBatchWrapper86_f3958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 63) = a (.wire 10 39) * a (.virt 1969) := by
  have c14268 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14269 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14270 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_215_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_15
  simp only [← c14268, ← c14269, ← c14270] at e_215_15
  have hr := e_215_15
  linear_combination hr

theorem publicBatchWrapper86_f3959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 67) = a (.wire 10 75) * a (.virt 2011) := by
  have c14271 := (publicBatchWrapper86_copies445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14272 := (publicBatchWrapper86_copies446 a h).1
  have c14273 := (publicBatchWrapper86_copies446 a h).2.1
  have e_215_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_16
  simp only [← c14271, ← c14272, ← c14273] at e_215_16
  have hr := e_215_16
  linear_combination hr

theorem publicBatchWrapper86_f3960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 71) = a (.wire 10 75) * a (.virt 2012) := by
  have c14274 := (publicBatchWrapper86_copies446 a h).2.2.1
  have c14275 := (publicBatchWrapper86_copies446 a h).2.2.2.1
  have c14276 := (publicBatchWrapper86_copies446 a h).2.2.2.2.1
  have e_215_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_17
  simp only [← c14274, ← c14275, ← c14276] at e_215_17
  have hr := e_215_17
  linear_combination hr

theorem publicBatchWrapper86_f3961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 75) = a (.wire 10 75) * a (.virt 2013) := by
  have c14277 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.1
  have c14278 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.1
  have c14279 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.1
  have e_215_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_18
  simp only [← c14277, ← c14278, ← c14279] at e_215_18
  have hr := e_215_18
  linear_combination hr

theorem publicBatchWrapper86_f3962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 215 79) = a (.wire 10 75) * a (.virt 2014) := by
  have c14280 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.1
  have c14281 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.1
  have c14282 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_215_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row215 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_215_19
  simp only [← c14280, ← c14281, ← c14282] at e_215_19
  have hr := e_215_19
  linear_combination hr

theorem publicBatchWrapper86_f3963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 3) = a (.wire 10 75) * a (.virt 2016) := by
  have c14283 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14284 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14285 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_216_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_0
  simp only [← c14283, ← c14284, ← c14285] at e_216_0
  have hr := e_216_0
  linear_combination hr

theorem publicBatchWrapper86_f3964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 7) = a (.wire 10 75) * a (.virt 2017) := by
  have c14286 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14287 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14288 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_216_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_1
  simp only [← c14286, ← c14287, ← c14288] at e_216_1
  have hr := e_216_1
  linear_combination hr

theorem publicBatchWrapper86_f3965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 11) = a (.wire 10 75) * a (.virt 2018) := by
  have c14289 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14290 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14291 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_216_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_2
  simp only [← c14289, ← c14290, ← c14291] at e_216_2
  have hr := e_216_2
  linear_combination hr

theorem publicBatchWrapper86_f3966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 15) = a (.wire 10 75) * a (.virt 2019) := by
  have c14292 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14293 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14294 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_216_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_3
  simp only [← c14292, ← c14293, ← c14294] at e_216_3
  have hr := e_216_3
  linear_combination hr

theorem publicBatchWrapper86_f3967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 19) = a (.wire 10 75) * a (.virt 2021) := by
  have c14295 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14296 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14297 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_216_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_4
  simp only [← c14295, ← c14296, ← c14297] at e_216_4
  have hr := e_216_4
  linear_combination hr

theorem publicBatchWrapper86_f3968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 23) = a (.wire 10 75) * a (.virt 2022) := by
  have c14298 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14299 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14300 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_216_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_5
  simp only [← c14298, ← c14299, ← c14300] at e_216_5
  have hr := e_216_5
  linear_combination hr

theorem publicBatchWrapper86_f3969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 27) = a (.wire 10 75) * a (.virt 2023) := by
  have c14301 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14302 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14303 := (publicBatchWrapper86_copies446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_216_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_6
  simp only [← c14301, ← c14302, ← c14303] at e_216_6
  have hr := e_216_6
  linear_combination hr

theorem publicBatchWrapper86_f3970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 31) = a (.wire 10 75) * a (.virt 2024) := by
  have c14304 := (publicBatchWrapper86_copies447 a h).1
  have c14305 := (publicBatchWrapper86_copies447 a h).2.1
  have c14306 := (publicBatchWrapper86_copies447 a h).2.2.1
  have e_216_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_7
  simp only [← c14304, ← c14305, ← c14306] at e_216_7
  have hr := e_216_7
  linear_combination hr

theorem publicBatchWrapper86_f3971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 35) = a (.wire 10 75) * a (.virt 2026) := by
  have c14307 := (publicBatchWrapper86_copies447 a h).2.2.2.1
  have c14308 := (publicBatchWrapper86_copies447 a h).2.2.2.2.1
  have c14309 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.1
  have e_216_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_8
  simp only [← c14307, ← c14308, ← c14309] at e_216_8
  have hr := e_216_8
  linear_combination hr

theorem publicBatchWrapper86_f3972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 39) = a (.wire 10 75) * a (.virt 2027) := by
  have c14310 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.1
  have c14311 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.1
  have c14312 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.1
  have e_216_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_9
  simp only [← c14310, ← c14311, ← c14312] at e_216_9
  have hr := e_216_9
  linear_combination hr

theorem publicBatchWrapper86_f3973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 43) = a (.wire 10 75) * a (.virt 2028) := by
  have c14313 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.1
  have c14314 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14315 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_216_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_10
  simp only [← c14313, ← c14314, ← c14315] at e_216_10
  have hr := e_216_10
  linear_combination hr

theorem publicBatchWrapper86_f3974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 47) = a (.wire 10 75) * a (.virt 2029) := by
  have c14316 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14317 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14318 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_216_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_11
  simp only [← c14316, ← c14317, ← c14318] at e_216_11
  have hr := e_216_11
  linear_combination hr

theorem publicBatchWrapper86_f3975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 51) = a (.wire 10 75) * a (.virt 2031) := by
  have c14319 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14320 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14321 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_216_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_12
  simp only [← c14319, ← c14320, ← c14321] at e_216_12
  have hr := e_216_12
  linear_combination hr

theorem publicBatchWrapper86_f3976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 55) = a (.wire 10 75) * a (.virt 2032) := by
  have c14322 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14323 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14324 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_216_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_13
  simp only [← c14322, ← c14323, ← c14324] at e_216_13
  have hr := e_216_13
  linear_combination hr

theorem publicBatchWrapper86_f3977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 59) = a (.wire 10 75) * a (.virt 2033) := by
  have c14325 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14326 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14327 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_216_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_14
  simp only [← c14325, ← c14326, ← c14327] at e_216_14
  have hr := e_216_14
  linear_combination hr

theorem publicBatchWrapper86_f3978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 63) = a (.wire 10 75) * a (.virt 2034) := by
  have c14328 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14329 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14330 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_216_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_15
  simp only [← c14328, ← c14329, ← c14330] at e_216_15
  have hr := e_216_15
  linear_combination hr

theorem publicBatchWrapper86_f3979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 67) = a (.wire 10 75) * a (.virt 2036) := by
  have c14331 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14332 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14333 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_216_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_16
  simp only [← c14331, ← c14332, ← c14333] at e_216_16
  have hr := e_216_16
  linear_combination hr

theorem publicBatchWrapper86_f3980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 71) = a (.wire 10 75) * a (.virt 2037) := by
  have c14334 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14335 := (publicBatchWrapper86_copies447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14336 := (publicBatchWrapper86_copies448 a h).1
  have e_216_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_17
  simp only [← c14334, ← c14335, ← c14336] at e_216_17
  have hr := e_216_17
  linear_combination hr

theorem publicBatchWrapper86_f3981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 75) = a (.wire 10 75) * a (.virt 2038) := by
  have c14337 := (publicBatchWrapper86_copies448 a h).2.1
  have c14338 := (publicBatchWrapper86_copies448 a h).2.2.1
  have c14339 := (publicBatchWrapper86_copies448 a h).2.2.2.1
  have e_216_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_18
  simp only [← c14337, ← c14338, ← c14339] at e_216_18
  have hr := e_216_18
  linear_combination hr

theorem publicBatchWrapper86_f3982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 216 79) = a (.wire 10 75) * a (.virt 2039) := by
  have c14340 := (publicBatchWrapper86_copies448 a h).2.2.2.2.1
  have c14341 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.1
  have c14342 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.1
  have e_216_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row216 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_216_19
  simp only [← c14340, ← c14341, ← c14342] at e_216_19
  have hr := e_216_19
  linear_combination hr

theorem publicBatchWrapper86_f3983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 3) = a (.wire 10 75) * a (.virt 2041) := by
  have c14343 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.1
  have c14344 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.1
  have c14345 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.1
  have e_217_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_0
  simp only [← c14343, ← c14344, ← c14345] at e_217_0
  have hr := e_217_0
  linear_combination hr

theorem publicBatchWrapper86_f3984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 7) = a (.wire 10 75) * a (.virt 2042) := by
  have c14346 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14347 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14348 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_217_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_1
  simp only [← c14346, ← c14347, ← c14348] at e_217_1
  have hr := e_217_1
  linear_combination hr

theorem publicBatchWrapper86_f3985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 11) = a (.wire 10 75) * a (.virt 2043) := by
  have c14349 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14350 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14351 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_217_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_2
  simp only [← c14349, ← c14350, ← c14351] at e_217_2
  have hr := e_217_2
  linear_combination hr

theorem publicBatchWrapper86_f3986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 15) = a (.wire 10 75) * a (.virt 2044) := by
  have c14352 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14353 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14354 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_217_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_3
  simp only [← c14352, ← c14353, ← c14354] at e_217_3
  have hr := e_217_3
  linear_combination hr

theorem publicBatchWrapper86_f3987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 19) = a (.wire 10 75) * a (.virt 2046) := by
  have c14355 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14356 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14357 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_217_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_4
  simp only [← c14355, ← c14356, ← c14357] at e_217_4
  have hr := e_217_4
  linear_combination hr

theorem publicBatchWrapper86_f3988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 23) = a (.wire 10 75) * a (.virt 2047) := by
  have c14358 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14359 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14360 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_217_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_5
  simp only [← c14358, ← c14359, ← c14360] at e_217_5
  have hr := e_217_5
  linear_combination hr

theorem publicBatchWrapper86_f3989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 27) = a (.wire 10 75) * a (.virt 2048) := by
  have c14361 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14362 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14363 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_217_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_6
  simp only [← c14361, ← c14362, ← c14363] at e_217_6
  have hr := e_217_6
  linear_combination hr

theorem publicBatchWrapper86_f3990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 31) = a (.wire 10 75) * a (.virt 2049) := by
  have c14364 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14365 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14366 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_217_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_7
  simp only [← c14364, ← c14365, ← c14366] at e_217_7
  have hr := e_217_7
  linear_combination hr

theorem publicBatchWrapper86_f3991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 35) = a (.wire 10 75) * a (.virt 2051) := by
  have c14367 := (publicBatchWrapper86_copies448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14368 := (publicBatchWrapper86_copies449 a h).1
  have c14369 := (publicBatchWrapper86_copies449 a h).2.1
  have e_217_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_8
  simp only [← c14367, ← c14368, ← c14369] at e_217_8
  have hr := e_217_8
  linear_combination hr

theorem publicBatchWrapper86_f3992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 39) = a (.wire 10 75) * a (.virt 2052) := by
  have c14370 := (publicBatchWrapper86_copies449 a h).2.2.1
  have c14371 := (publicBatchWrapper86_copies449 a h).2.2.2.1
  have c14372 := (publicBatchWrapper86_copies449 a h).2.2.2.2.1
  have e_217_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_9
  simp only [← c14370, ← c14371, ← c14372] at e_217_9
  have hr := e_217_9
  linear_combination hr

theorem publicBatchWrapper86_f3993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 43) = a (.wire 10 75) * a (.virt 2053) := by
  have c14373 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.1
  have c14374 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.1
  have c14375 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.1
  have e_217_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_10
  simp only [← c14373, ← c14374, ← c14375] at e_217_10
  have hr := e_217_10
  linear_combination hr

theorem publicBatchWrapper86_f3994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 47) = a (.wire 10 75) * a (.virt 2054) := by
  have c14376 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.1
  have c14377 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.1
  have c14378 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_217_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_11
  simp only [← c14376, ← c14377, ← c14378] at e_217_11
  have hr := e_217_11
  linear_combination hr

theorem publicBatchWrapper86_f3995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 51) = a (.wire 10 75) * a (.virt 2056) := by
  have c14379 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14380 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14381 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_217_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_12
  simp only [← c14379, ← c14380, ← c14381] at e_217_12
  have hr := e_217_12
  linear_combination hr

theorem publicBatchWrapper86_f3996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 55) = a (.wire 10 75) * a (.virt 2057) := by
  have c14382 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14383 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14384 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_217_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_13
  simp only [← c14382, ← c14383, ← c14384] at e_217_13
  have hr := e_217_13
  linear_combination hr

theorem publicBatchWrapper86_f3997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 59) = a (.wire 10 75) * a (.virt 2058) := by
  have c14385 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14386 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14387 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_217_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_14
  simp only [← c14385, ← c14386, ← c14387] at e_217_14
  have hr := e_217_14
  linear_combination hr

theorem publicBatchWrapper86_f3998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 63) = a (.wire 10 75) * a (.virt 2059) := by
  have c14388 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14389 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14390 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_217_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_15
  simp only [← c14388, ← c14389, ← c14390] at e_217_15
  have hr := e_217_15
  linear_combination hr

theorem publicBatchWrapper86_f3999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 67) = a (.wire 10 75) * a (.virt 2061) := by
  have c14391 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14392 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14393 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_217_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_16
  simp only [← c14391, ← c14392, ← c14393] at e_217_16
  have hr := e_217_16
  linear_combination hr

theorem publicBatchWrapper86_f4000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 71) = a (.wire 10 75) * a (.virt 2062) := by
  have c14394 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14395 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14396 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_217_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_17
  simp only [← c14394, ← c14395, ← c14396] at e_217_17
  have hr := e_217_17
  linear_combination hr

theorem publicBatchWrapper86_f4001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 75) = a (.wire 10 75) * a (.virt 2063) := by
  have c14397 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14398 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14399 := (publicBatchWrapper86_copies449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_217_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_18
  simp only [← c14397, ← c14398, ← c14399] at e_217_18
  have hr := e_217_18
  linear_combination hr

theorem publicBatchWrapper86_f4002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 217 79) = a (.wire 10 75) * a (.virt 2064) := by
  have c14400 := (publicBatchWrapper86_copies450 a h).1
  have c14401 := (publicBatchWrapper86_copies450 a h).2.1
  have c14402 := (publicBatchWrapper86_copies450 a h).2.2.1
  have e_217_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row217 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_217_19
  simp only [← c14400, ← c14401, ← c14402] at e_217_19
  have hr := e_217_19
  linear_combination hr

theorem publicBatchWrapper86_f4003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 3) = a (.wire 10 75) * a (.virt 2066) := by
  have c14403 := (publicBatchWrapper86_copies450 a h).2.2.2.1
  have c14404 := (publicBatchWrapper86_copies450 a h).2.2.2.2.1
  have c14405 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.1
  have e_218_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_0
  simp only [← c14403, ← c14404, ← c14405] at e_218_0
  have hr := e_218_0
  linear_combination hr

theorem publicBatchWrapper86_f4004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 7) = a (.wire 10 75) * a (.virt 2067) := by
  have c14406 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.1
  have c14407 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.1
  have c14408 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.1
  have e_218_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_1
  simp only [← c14406, ← c14407, ← c14408] at e_218_1
  have hr := e_218_1
  linear_combination hr

theorem publicBatchWrapper86_f4005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 11) = a (.wire 10 75) * a (.virt 2068) := by
  have c14409 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.1
  have c14410 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14411 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_218_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_2
  simp only [← c14409, ← c14410, ← c14411] at e_218_2
  have hr := e_218_2
  linear_combination hr

theorem publicBatchWrapper86_f4006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 15) = a (.wire 10 75) * a (.virt 2069) := by
  have c14412 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14413 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14414 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_218_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_3
  simp only [← c14412, ← c14413, ← c14414] at e_218_3
  have hr := e_218_3
  linear_combination hr

theorem publicBatchWrapper86_f4007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 19) = a (.wire 10 75) * a (.virt 2071) := by
  have c14415 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14416 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14417 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_218_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_4
  simp only [← c14415, ← c14416, ← c14417] at e_218_4
  have hr := e_218_4
  linear_combination hr

theorem publicBatchWrapper86_f4008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 23) = a (.wire 10 75) * a (.virt 2072) := by
  have c14418 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14419 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14420 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_218_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_5
  simp only [← c14418, ← c14419, ← c14420] at e_218_5
  have hr := e_218_5
  linear_combination hr

theorem publicBatchWrapper86_f4009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 27) = a (.wire 10 75) * a (.virt 2073) := by
  have c14421 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14422 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14423 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_218_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_6
  simp only [← c14421, ← c14422, ← c14423] at e_218_6
  have hr := e_218_6
  linear_combination hr

theorem publicBatchWrapper86_f4010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 31) = a (.wire 10 75) * a (.virt 2074) := by
  have c14424 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14425 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14426 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_218_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_7
  simp only [← c14424, ← c14425, ← c14426] at e_218_7
  have hr := e_218_7
  linear_combination hr

theorem publicBatchWrapper86_f4011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 35) = a (.wire 10 75) * a (.virt 2076) := by
  have c14427 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14428 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14429 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_218_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_8
  simp only [← c14427, ← c14428, ← c14429] at e_218_8
  have hr := e_218_8
  linear_combination hr

theorem publicBatchWrapper86_f4012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 39) = a (.wire 10 75) * a (.virt 2077) := by
  have c14430 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14431 := (publicBatchWrapper86_copies450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14432 := (publicBatchWrapper86_copies451 a h).1
  have e_218_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_9
  simp only [← c14430, ← c14431, ← c14432] at e_218_9
  have hr := e_218_9
  linear_combination hr

theorem publicBatchWrapper86_f4013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 43) = a (.wire 10 75) * a (.virt 2078) := by
  have c14433 := (publicBatchWrapper86_copies451 a h).2.1
  have c14434 := (publicBatchWrapper86_copies451 a h).2.2.1
  have c14435 := (publicBatchWrapper86_copies451 a h).2.2.2.1
  have e_218_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_10
  simp only [← c14433, ← c14434, ← c14435] at e_218_10
  have hr := e_218_10
  linear_combination hr

theorem publicBatchWrapper86_f4014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 47) = a (.wire 10 75) * a (.virt 2079) := by
  have c14436 := (publicBatchWrapper86_copies451 a h).2.2.2.2.1
  have c14437 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.1
  have c14438 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.1
  have e_218_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_11
  simp only [← c14436, ← c14437, ← c14438] at e_218_11
  have hr := e_218_11
  linear_combination hr

theorem publicBatchWrapper86_f4015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 51) = a (.wire 10 75) * a (.virt 2081) := by
  have c14439 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.1
  have c14440 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.1
  have c14441 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.1
  have e_218_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_12
  simp only [← c14439, ← c14440, ← c14441] at e_218_12
  have hr := e_218_12
  linear_combination hr

theorem publicBatchWrapper86_f4016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 55) = a (.wire 10 75) * a (.virt 2082) := by
  have c14442 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14443 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14444 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_218_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_13
  simp only [← c14442, ← c14443, ← c14444] at e_218_13
  have hr := e_218_13
  linear_combination hr

theorem publicBatchWrapper86_f4017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 59) = a (.wire 10 75) * a (.virt 2083) := by
  have c14445 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14446 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14447 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_218_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_14
  simp only [← c14445, ← c14446, ← c14447] at e_218_14
  have hr := e_218_14
  linear_combination hr

theorem publicBatchWrapper86_f4018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 63) = a (.wire 10 75) * a (.virt 2084) := by
  have c14448 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14449 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14450 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_218_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_15
  simp only [← c14448, ← c14449, ← c14450] at e_218_15
  have hr := e_218_15
  linear_combination hr

theorem publicBatchWrapper86_f4019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 67) = a (.wire 10 75) * a (.virt 2086) := by
  have c14451 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14452 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14453 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_218_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_16
  simp only [← c14451, ← c14452, ← c14453] at e_218_16
  have hr := e_218_16
  linear_combination hr

theorem publicBatchWrapper86_f4020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 71) = a (.wire 10 75) * a (.virt 2087) := by
  have c14454 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14455 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14456 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_218_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_17
  simp only [← c14454, ← c14455, ← c14456] at e_218_17
  have hr := e_218_17
  linear_combination hr

theorem publicBatchWrapper86_f4021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 75) = a (.wire 10 75) * a (.virt 2088) := by
  have c14457 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14458 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14459 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_218_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_18
  simp only [← c14457, ← c14458, ← c14459] at e_218_18
  have hr := e_218_18
  linear_combination hr

theorem publicBatchWrapper86_f4022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 218 79) = a (.wire 10 75) * a (.virt 2089) := by
  have c14460 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14461 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14462 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_218_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row218 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_218_19
  simp only [← c14460, ← c14461, ← c14462] at e_218_19
  have hr := e_218_19
  linear_combination hr

theorem publicBatchWrapper86_f4023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 3) = a (.wire 10 75) * a (.virt 2091) := by
  have c14463 := (publicBatchWrapper86_copies451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14464 := (publicBatchWrapper86_copies452 a h).1
  have c14465 := (publicBatchWrapper86_copies452 a h).2.1
  have e_219_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_0
  simp only [← c14463, ← c14464, ← c14465] at e_219_0
  have hr := e_219_0
  linear_combination hr

theorem publicBatchWrapper86_f4024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 7) = a (.wire 10 75) * a (.virt 2092) := by
  have c14466 := (publicBatchWrapper86_copies452 a h).2.2.1
  have c14467 := (publicBatchWrapper86_copies452 a h).2.2.2.1
  have c14468 := (publicBatchWrapper86_copies452 a h).2.2.2.2.1
  have e_219_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_1
  simp only [← c14466, ← c14467, ← c14468] at e_219_1
  have hr := e_219_1
  linear_combination hr

theorem publicBatchWrapper86_f4025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 11) = a (.wire 10 75) * a (.virt 2093) := by
  have c14469 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.1
  have c14470 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.1
  have c14471 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.1
  have e_219_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_2
  simp only [← c14469, ← c14470, ← c14471] at e_219_2
  have hr := e_219_2
  linear_combination hr

theorem publicBatchWrapper86_f4026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 15) = a (.wire 10 75) * a (.virt 2094) := by
  have c14472 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.1
  have c14473 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.1
  have c14474 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_219_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_3
  simp only [← c14472, ← c14473, ← c14474] at e_219_3
  have hr := e_219_3
  linear_combination hr

theorem publicBatchWrapper86_f4027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 19) = a (.wire 10 75) * a (.virt 2096) := by
  have c14475 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14476 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14477 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_219_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_4
  simp only [← c14475, ← c14476, ← c14477] at e_219_4
  have hr := e_219_4
  linear_combination hr

theorem publicBatchWrapper86_f4028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 23) = a (.wire 10 75) * a (.virt 2097) := by
  have c14478 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14479 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14480 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_219_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_5
  simp only [← c14478, ← c14479, ← c14480] at e_219_5
  have hr := e_219_5
  linear_combination hr

theorem publicBatchWrapper86_f4029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 27) = a (.wire 10 75) * a (.virt 2098) := by
  have c14481 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14482 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14483 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_219_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_6
  simp only [← c14481, ← c14482, ← c14483] at e_219_6
  have hr := e_219_6
  linear_combination hr

theorem publicBatchWrapper86_f4030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 31) = a (.wire 10 75) * a (.virt 2099) := by
  have c14484 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14485 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14486 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_219_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_7
  simp only [← c14484, ← c14485, ← c14486] at e_219_7
  have hr := e_219_7
  linear_combination hr

theorem publicBatchWrapper86_f4031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 35) = a (.wire 10 75) * a (.virt 2101) := by
  have c14487 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14488 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14489 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_219_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_8
  simp only [← c14487, ← c14488, ← c14489] at e_219_8
  have hr := e_219_8
  linear_combination hr

theorem publicBatchWrapper86_f4032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 39) = a (.wire 10 75) * a (.virt 2102) := by
  have c14490 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14491 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14492 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_219_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_9
  simp only [← c14490, ← c14491, ← c14492] at e_219_9
  have hr := e_219_9
  linear_combination hr

theorem publicBatchWrapper86_f4033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 43) = a (.wire 10 75) * a (.virt 2103) := by
  have c14493 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14494 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14495 := (publicBatchWrapper86_copies452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_219_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_10
  simp only [← c14493, ← c14494, ← c14495] at e_219_10
  have hr := e_219_10
  linear_combination hr

theorem publicBatchWrapper86_f4034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 47) = a (.wire 10 75) * a (.virt 2104) := by
  have c14496 := (publicBatchWrapper86_copies453 a h).1
  have c14497 := (publicBatchWrapper86_copies453 a h).2.1
  have c14498 := (publicBatchWrapper86_copies453 a h).2.2.1
  have e_219_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_11
  simp only [← c14496, ← c14497, ← c14498] at e_219_11
  have hr := e_219_11
  linear_combination hr

theorem publicBatchWrapper86_f4035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 51) = a (.wire 10 75) * a (.virt 2106) := by
  have c14499 := (publicBatchWrapper86_copies453 a h).2.2.2.1
  have c14500 := (publicBatchWrapper86_copies453 a h).2.2.2.2.1
  have c14501 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.1
  have e_219_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_12
  simp only [← c14499, ← c14500, ← c14501] at e_219_12
  have hr := e_219_12
  linear_combination hr

theorem publicBatchWrapper86_f4036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 55) = a (.wire 10 75) * a (.virt 2107) := by
  have c14502 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.1
  have c14503 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.1
  have c14504 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.1
  have e_219_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_13
  simp only [← c14502, ← c14503, ← c14504] at e_219_13
  have hr := e_219_13
  linear_combination hr

theorem publicBatchWrapper86_f4037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 59) = a (.wire 10 75) * a (.virt 2108) := by
  have c14505 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.1
  have c14506 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14507 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_219_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_14
  simp only [← c14505, ← c14506, ← c14507] at e_219_14
  have hr := e_219_14
  linear_combination hr

theorem publicBatchWrapper86_f4038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 63) = a (.wire 10 75) * a (.virt 2109) := by
  have c14508 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14509 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14510 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_219_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_15
  simp only [← c14508, ← c14509, ← c14510] at e_219_15
  have hr := e_219_15
  linear_combination hr

theorem publicBatchWrapper86_f4039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 67) = a (.wire 10 75) * a (.virt 2111) := by
  have c14511 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14512 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14513 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_219_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_16
  simp only [← c14511, ← c14512, ← c14513] at e_219_16
  have hr := e_219_16
  linear_combination hr

theorem publicBatchWrapper86_f4040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 71) = a (.wire 10 75) * a (.virt 2112) := by
  have c14514 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14515 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14516 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_219_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_17
  simp only [← c14514, ← c14515, ← c14516] at e_219_17
  have hr := e_219_17
  linear_combination hr

theorem publicBatchWrapper86_f4041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 75) = a (.wire 10 75) * a (.virt 2113) := by
  have c14517 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14518 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14519 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_219_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_18
  simp only [← c14517, ← c14518, ← c14519] at e_219_18
  have hr := e_219_18
  linear_combination hr

theorem publicBatchWrapper86_f4042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 219 79) = a (.wire 10 75) * a (.virt 2114) := by
  have c14520 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14521 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14522 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_219_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row219 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_219_19
  simp only [← c14520, ← c14521, ← c14522] at e_219_19
  have hr := e_219_19
  linear_combination hr

theorem publicBatchWrapper86_f4043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 3) = a (.wire 10 75) * a (.virt 2116) := by
  have c14523 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14524 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14525 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_220_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_0
  simp only [← c14523, ← c14524, ← c14525] at e_220_0
  have hr := e_220_0
  linear_combination hr

theorem publicBatchWrapper86_f4044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 7) = a (.wire 10 75) * a (.virt 2117) := by
  have c14526 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14527 := (publicBatchWrapper86_copies453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14528 := (publicBatchWrapper86_copies454 a h).1
  have e_220_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_1
  simp only [← c14526, ← c14527, ← c14528] at e_220_1
  have hr := e_220_1
  linear_combination hr

theorem publicBatchWrapper86_f4045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 11) = a (.wire 10 75) * a (.virt 2118) := by
  have c14529 := (publicBatchWrapper86_copies454 a h).2.1
  have c14530 := (publicBatchWrapper86_copies454 a h).2.2.1
  have c14531 := (publicBatchWrapper86_copies454 a h).2.2.2.1
  have e_220_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_2
  simp only [← c14529, ← c14530, ← c14531] at e_220_2
  have hr := e_220_2
  linear_combination hr

theorem publicBatchWrapper86_f4046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 15) = a (.wire 10 75) * a (.virt 2119) := by
  have c14532 := (publicBatchWrapper86_copies454 a h).2.2.2.2.1
  have c14533 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.1
  have c14534 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.1
  have e_220_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_3
  simp only [← c14532, ← c14533, ← c14534] at e_220_3
  have hr := e_220_3
  linear_combination hr

theorem publicBatchWrapper86_f4047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 19) = a (.wire 10 75) * a (.virt 2121) := by
  have c14535 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.1
  have c14536 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.1
  have c14537 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.1
  have e_220_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_4
  simp only [← c14535, ← c14536, ← c14537] at e_220_4
  have hr := e_220_4
  linear_combination hr

theorem publicBatchWrapper86_f4048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 23) = a (.wire 10 75) * a (.virt 2122) := by
  have c14538 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14539 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14540 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_220_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_5
  simp only [← c14538, ← c14539, ← c14540] at e_220_5
  have hr := e_220_5
  linear_combination hr

theorem publicBatchWrapper86_f4049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 27) = a (.wire 10 75) * a (.virt 2123) := by
  have c14541 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14542 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14543 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_220_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_6
  simp only [← c14541, ← c14542, ← c14543] at e_220_6
  have hr := e_220_6
  linear_combination hr

theorem publicBatchWrapper86_f4050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 31) = a (.wire 10 75) * a (.virt 2124) := by
  have c14544 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14545 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14546 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_220_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_7
  simp only [← c14544, ← c14545, ← c14546] at e_220_7
  have hr := e_220_7
  linear_combination hr

theorem publicBatchWrapper86_f4051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 35) = a (.wire 10 75) * a (.virt 2126) := by
  have c14547 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14548 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14549 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_220_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_8
  simp only [← c14547, ← c14548, ← c14549] at e_220_8
  have hr := e_220_8
  linear_combination hr

theorem publicBatchWrapper86_f4052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 39) = a (.wire 10 75) * a (.virt 2127) := by
  have c14550 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14551 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14552 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_220_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_9
  simp only [← c14550, ← c14551, ← c14552] at e_220_9
  have hr := e_220_9
  linear_combination hr

theorem publicBatchWrapper86_f4053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 43) = a (.wire 10 75) * a (.virt 2128) := by
  have c14553 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14554 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14555 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_220_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_10
  simp only [← c14553, ← c14554, ← c14555] at e_220_10
  have hr := e_220_10
  linear_combination hr

theorem publicBatchWrapper86_f4054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 47) = a (.wire 10 75) * a (.virt 2129) := by
  have c14556 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14557 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14558 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_220_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_11
  simp only [← c14556, ← c14557, ← c14558] at e_220_11
  have hr := e_220_11
  linear_combination hr

theorem publicBatchWrapper86_f4055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 51) = a (.wire 10 75) * a (.virt 2131) := by
  have c14559 := (publicBatchWrapper86_copies454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14560 := (publicBatchWrapper86_copies455 a h).1
  have c14561 := (publicBatchWrapper86_copies455 a h).2.1
  have e_220_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_12
  simp only [← c14559, ← c14560, ← c14561] at e_220_12
  have hr := e_220_12
  linear_combination hr

theorem publicBatchWrapper86_f4056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 55) = a (.wire 10 75) * a (.virt 2132) := by
  have c14562 := (publicBatchWrapper86_copies455 a h).2.2.1
  have c14563 := (publicBatchWrapper86_copies455 a h).2.2.2.1
  have c14564 := (publicBatchWrapper86_copies455 a h).2.2.2.2.1
  have e_220_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_13
  simp only [← c14562, ← c14563, ← c14564] at e_220_13
  have hr := e_220_13
  linear_combination hr

theorem publicBatchWrapper86_f4057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 59) = a (.wire 10 75) * a (.virt 2133) := by
  have c14565 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.1
  have c14566 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.1
  have c14567 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.1
  have e_220_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_14
  simp only [← c14565, ← c14566, ← c14567] at e_220_14
  have hr := e_220_14
  linear_combination hr

theorem publicBatchWrapper86_f4058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 63) = a (.wire 10 75) * a (.virt 2134) := by
  have c14568 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.1
  have c14569 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.1
  have c14570 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_220_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_15
  simp only [← c14568, ← c14569, ← c14570] at e_220_15
  have hr := e_220_15
  linear_combination hr

theorem publicBatchWrapper86_f4059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 67) = a (.wire 10 75) * a (.virt 2136) := by
  have c14571 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14572 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14573 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_220_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_16
  simp only [← c14571, ← c14572, ← c14573] at e_220_16
  have hr := e_220_16
  linear_combination hr

theorem publicBatchWrapper86_f4060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 71) = a (.wire 10 75) * a (.virt 2137) := by
  have c14574 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14575 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14576 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_220_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_17
  simp only [← c14574, ← c14575, ← c14576] at e_220_17
  have hr := e_220_17
  linear_combination hr

theorem publicBatchWrapper86_f4061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 75) = a (.wire 10 75) * a (.virt 2138) := by
  have c14577 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14578 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14579 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_220_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_18
  simp only [← c14577, ← c14578, ← c14579] at e_220_18
  have hr := e_220_18
  linear_combination hr

theorem publicBatchWrapper86_f4062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 220 79) = a (.wire 10 75) * a (.virt 2139) := by
  have c14580 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14581 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14582 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_220_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row220 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_220_19
  simp only [← c14580, ← c14581, ← c14582] at e_220_19
  have hr := e_220_19
  linear_combination hr

theorem publicBatchWrapper86_f4063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 3) = a (.wire 10 75) * a (.virt 2141) := by
  have c14583 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14584 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14585 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_221_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_0
  simp only [← c14583, ← c14584, ← c14585] at e_221_0
  have hr := e_221_0
  linear_combination hr

theorem publicBatchWrapper86_f4064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 7) = a (.wire 10 75) * a (.virt 2142) := by
  have c14586 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14587 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14588 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_221_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_1
  simp only [← c14586, ← c14587, ← c14588] at e_221_1
  have hr := e_221_1
  linear_combination hr

theorem publicBatchWrapper86_f4065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 11) = a (.wire 10 75) * a (.virt 2143) := by
  have c14589 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14590 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14591 := (publicBatchWrapper86_copies455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_221_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_2
  simp only [← c14589, ← c14590, ← c14591] at e_221_2
  have hr := e_221_2
  linear_combination hr

theorem publicBatchWrapper86_f4066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 15) = a (.wire 10 75) * a (.virt 2144) := by
  have c14592 := (publicBatchWrapper86_copies456 a h).1
  have c14593 := (publicBatchWrapper86_copies456 a h).2.1
  have c14594 := (publicBatchWrapper86_copies456 a h).2.2.1
  have e_221_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_3
  simp only [← c14592, ← c14593, ← c14594] at e_221_3
  have hr := e_221_3
  linear_combination hr

theorem publicBatchWrapper86_f4067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 19) = a (.wire 10 75) * a (.virt 2146) := by
  have c14595 := (publicBatchWrapper86_copies456 a h).2.2.2.1
  have c14596 := (publicBatchWrapper86_copies456 a h).2.2.2.2.1
  have c14597 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.1
  have e_221_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_4
  simp only [← c14595, ← c14596, ← c14597] at e_221_4
  have hr := e_221_4
  linear_combination hr

theorem publicBatchWrapper86_f4068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 23) = a (.wire 10 75) * a (.virt 2147) := by
  have c14598 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.1
  have c14599 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.1
  have c14600 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.1
  have e_221_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_5
  simp only [← c14598, ← c14599, ← c14600] at e_221_5
  have hr := e_221_5
  linear_combination hr

theorem publicBatchWrapper86_f4069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 27) = a (.wire 10 75) * a (.virt 2148) := by
  have c14601 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.1
  have c14602 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14603 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_221_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_6
  simp only [← c14601, ← c14602, ← c14603] at e_221_6
  have hr := e_221_6
  linear_combination hr

theorem publicBatchWrapper86_f4070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 31) = a (.wire 10 75) * a (.virt 2149) := by
  have c14604 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14605 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14606 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_221_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_7
  simp only [← c14604, ← c14605, ← c14606] at e_221_7
  have hr := e_221_7
  linear_combination hr

theorem publicBatchWrapper86_f4071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 35) = a (.wire 10 75) * a (.virt 2151) := by
  have c14607 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14608 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14609 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_221_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_8
  simp only [← c14607, ← c14608, ← c14609] at e_221_8
  have hr := e_221_8
  linear_combination hr

theorem publicBatchWrapper86_f4072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 39) = a (.wire 10 75) * a (.virt 2152) := by
  have c14610 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14611 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14612 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_221_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_9
  simp only [← c14610, ← c14611, ← c14612] at e_221_9
  have hr := e_221_9
  linear_combination hr

theorem publicBatchWrapper86_f4073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 43) = a (.wire 10 75) * a (.virt 2153) := by
  have c14613 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14614 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14615 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_221_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_10
  simp only [← c14613, ← c14614, ← c14615] at e_221_10
  have hr := e_221_10
  linear_combination hr

theorem publicBatchWrapper86_f4074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 47) = a (.wire 10 75) * a (.virt 2154) := by
  have c14616 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14617 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14618 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_221_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_11
  simp only [← c14616, ← c14617, ← c14618] at e_221_11
  have hr := e_221_11
  linear_combination hr

theorem publicBatchWrapper86_f4075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 51) = a (.wire 10 75) * a (.virt 2156) := by
  have c14619 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14620 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14621 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_221_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_12
  simp only [← c14619, ← c14620, ← c14621] at e_221_12
  have hr := e_221_12
  linear_combination hr

theorem publicBatchWrapper86_f4076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 55) = a (.wire 10 75) * a (.virt 2157) := by
  have c14622 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14623 := (publicBatchWrapper86_copies456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14624 := (publicBatchWrapper86_copies457 a h).1
  have e_221_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_13
  simp only [← c14622, ← c14623, ← c14624] at e_221_13
  have hr := e_221_13
  linear_combination hr

theorem publicBatchWrapper86_f4077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 59) = a (.wire 10 75) * a (.virt 2158) := by
  have c14625 := (publicBatchWrapper86_copies457 a h).2.1
  have c14626 := (publicBatchWrapper86_copies457 a h).2.2.1
  have c14627 := (publicBatchWrapper86_copies457 a h).2.2.2.1
  have e_221_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_14
  simp only [← c14625, ← c14626, ← c14627] at e_221_14
  have hr := e_221_14
  linear_combination hr

theorem publicBatchWrapper86_f4078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 63) = a (.wire 10 75) * a (.virt 2159) := by
  have c14628 := (publicBatchWrapper86_copies457 a h).2.2.2.2.1
  have c14629 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.1
  have c14630 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.1
  have e_221_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_15
  simp only [← c14628, ← c14629, ← c14630] at e_221_15
  have hr := e_221_15
  linear_combination hr

theorem publicBatchWrapper86_f4079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 67) = a (.wire 10 75) * a (.virt 2161) := by
  have c14631 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.1
  have c14632 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.1
  have c14633 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.1
  have e_221_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_16
  simp only [← c14631, ← c14632, ← c14633] at e_221_16
  have hr := e_221_16
  linear_combination hr

theorem publicBatchWrapper86_f4080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 71) = a (.wire 10 75) * a (.virt 2162) := by
  have c14634 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14635 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14636 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_221_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_17
  simp only [← c14634, ← c14635, ← c14636] at e_221_17
  have hr := e_221_17
  linear_combination hr

theorem publicBatchWrapper86_f4081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 75) = a (.wire 10 75) * a (.virt 2163) := by
  have c14637 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14638 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14639 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_221_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_18
  simp only [← c14637, ← c14638, ← c14639] at e_221_18
  have hr := e_221_18
  linear_combination hr

theorem publicBatchWrapper86_f4082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 221 79) = a (.wire 10 75) * a (.virt 2164) := by
  have c14640 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14641 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14642 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_221_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row221 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_221_19
  simp only [← c14640, ← c14641, ← c14642] at e_221_19
  have hr := e_221_19
  linear_combination hr

theorem publicBatchWrapper86_f4083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 3) = a (.wire 10 75) * a (.virt 2166) := by
  have c14643 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14644 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14645 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_222_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_0
  simp only [← c14643, ← c14644, ← c14645] at e_222_0
  have hr := e_222_0
  linear_combination hr

theorem publicBatchWrapper86_f4084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 7) = a (.wire 10 75) * a (.virt 2167) := by
  have c14646 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14647 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14648 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_222_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_1
  simp only [← c14646, ← c14647, ← c14648] at e_222_1
  have hr := e_222_1
  linear_combination hr

theorem publicBatchWrapper86_f4085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 11) = a (.wire 10 75) * a (.virt 2168) := by
  have c14649 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14650 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14651 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_222_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_2
  simp only [← c14649, ← c14650, ← c14651] at e_222_2
  have hr := e_222_2
  linear_combination hr

theorem publicBatchWrapper86_f4086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 15) = a (.wire 10 75) * a (.virt 2169) := by
  have c14652 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14653 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14654 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_222_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_3
  simp only [← c14652, ← c14653, ← c14654] at e_222_3
  have hr := e_222_3
  linear_combination hr

theorem publicBatchWrapper86_f4087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 19) = a (.wire 12 31) * a (.virt 2211) := by
  have c14655 := (publicBatchWrapper86_copies457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14656 := (publicBatchWrapper86_copies458 a h).1
  have c14657 := (publicBatchWrapper86_copies458 a h).2.1
  have e_222_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_4
  simp only [← c14655, ← c14656, ← c14657] at e_222_4
  have hr := e_222_4
  linear_combination hr

theorem publicBatchWrapper86_f4088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 23) = a (.wire 12 31) * a (.virt 2212) := by
  have c14658 := (publicBatchWrapper86_copies458 a h).2.2.1
  have c14659 := (publicBatchWrapper86_copies458 a h).2.2.2.1
  have c14660 := (publicBatchWrapper86_copies458 a h).2.2.2.2.1
  have e_222_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_5
  simp only [← c14658, ← c14659, ← c14660] at e_222_5
  have hr := e_222_5
  linear_combination hr

theorem publicBatchWrapper86_f4089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 27) = a (.wire 12 31) * a (.virt 2213) := by
  have c14661 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.1
  have c14662 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.1
  have c14663 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.1
  have e_222_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_6
  simp only [← c14661, ← c14662, ← c14663] at e_222_6
  have hr := e_222_6
  linear_combination hr

theorem publicBatchWrapper86_f4090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 31) = a (.wire 12 31) * a (.virt 2214) := by
  have c14664 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.1
  have c14665 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.1
  have c14666 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_222_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_7
  simp only [← c14664, ← c14665, ← c14666] at e_222_7
  have hr := e_222_7
  linear_combination hr

theorem publicBatchWrapper86_f4091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 35) = a (.wire 12 31) * a (.virt 2216) := by
  have c14667 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14668 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14669 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_222_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_8
  simp only [← c14667, ← c14668, ← c14669] at e_222_8
  have hr := e_222_8
  linear_combination hr

theorem publicBatchWrapper86_f4092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 39) = a (.wire 12 31) * a (.virt 2217) := by
  have c14670 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14671 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14672 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_222_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_9
  simp only [← c14670, ← c14671, ← c14672] at e_222_9
  have hr := e_222_9
  linear_combination hr

theorem publicBatchWrapper86_f4093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 43) = a (.wire 12 31) * a (.virt 2218) := by
  have c14673 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14674 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14675 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_222_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_10
  simp only [← c14673, ← c14674, ← c14675] at e_222_10
  have hr := e_222_10
  linear_combination hr

theorem publicBatchWrapper86_f4094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 47) = a (.wire 12 31) * a (.virt 2219) := by
  have c14676 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14677 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14678 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_222_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_11
  simp only [← c14676, ← c14677, ← c14678] at e_222_11
  have hr := e_222_11
  linear_combination hr

theorem publicBatchWrapper86_f4095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 51) = a (.wire 12 31) * a (.virt 2221) := by
  have c14679 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14680 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14681 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_222_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_12
  simp only [← c14679, ← c14680, ← c14681] at e_222_12
  have hr := e_222_12
  linear_combination hr

theorem publicBatchWrapper86_f4096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 55) = a (.wire 12 31) * a (.virt 2222) := by
  have c14682 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14683 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14684 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_222_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_13
  simp only [← c14682, ← c14683, ← c14684] at e_222_13
  have hr := e_222_13
  linear_combination hr

theorem publicBatchWrapper86_f4097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 59) = a (.wire 12 31) * a (.virt 2223) := by
  have c14685 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14686 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14687 := (publicBatchWrapper86_copies458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_222_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_14
  simp only [← c14685, ← c14686, ← c14687] at e_222_14
  have hr := e_222_14
  linear_combination hr

theorem publicBatchWrapper86_f4098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 63) = a (.wire 12 31) * a (.virt 2224) := by
  have c14688 := (publicBatchWrapper86_copies459 a h).1
  have c14689 := (publicBatchWrapper86_copies459 a h).2.1
  have c14690 := (publicBatchWrapper86_copies459 a h).2.2.1
  have e_222_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_15
  simp only [← c14688, ← c14689, ← c14690] at e_222_15
  have hr := e_222_15
  linear_combination hr

theorem publicBatchWrapper86_f4099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 67) = a (.wire 12 31) * a (.virt 2226) := by
  have c14691 := (publicBatchWrapper86_copies459 a h).2.2.2.1
  have c14692 := (publicBatchWrapper86_copies459 a h).2.2.2.2.1
  have c14693 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.1
  have e_222_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_16
  simp only [← c14691, ← c14692, ← c14693] at e_222_16
  have hr := e_222_16
  linear_combination hr

theorem publicBatchWrapper86_f4100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 71) = a (.wire 12 31) * a (.virt 2227) := by
  have c14694 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.1
  have c14695 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.1
  have c14696 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.1
  have e_222_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_17
  simp only [← c14694, ← c14695, ← c14696] at e_222_17
  have hr := e_222_17
  linear_combination hr

theorem publicBatchWrapper86_f4101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 75) = a (.wire 12 31) * a (.virt 2228) := by
  have c14697 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.1
  have c14698 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14699 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_222_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_18
  simp only [← c14697, ← c14698, ← c14699] at e_222_18
  have hr := e_222_18
  linear_combination hr

theorem publicBatchWrapper86_f4102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 222 79) = a (.wire 12 31) * a (.virt 2229) := by
  have c14700 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14701 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14702 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_222_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row222 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_222_19
  simp only [← c14700, ← c14701, ← c14702] at e_222_19
  have hr := e_222_19
  linear_combination hr

theorem publicBatchWrapper86_f4103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 3) = a (.wire 12 31) * a (.virt 2231) := by
  have c14703 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14704 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14705 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_223_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_0
  simp only [← c14703, ← c14704, ← c14705] at e_223_0
  have hr := e_223_0
  linear_combination hr

theorem publicBatchWrapper86_f4104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 7) = a (.wire 12 31) * a (.virt 2232) := by
  have c14706 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14707 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14708 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_223_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_1
  simp only [← c14706, ← c14707, ← c14708] at e_223_1
  have hr := e_223_1
  linear_combination hr

theorem publicBatchWrapper86_f4105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 11) = a (.wire 12 31) * a (.virt 2233) := by
  have c14709 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14710 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14711 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_223_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_2
  simp only [← c14709, ← c14710, ← c14711] at e_223_2
  have hr := e_223_2
  linear_combination hr

theorem publicBatchWrapper86_f4106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 15) = a (.wire 12 31) * a (.virt 2234) := by
  have c14712 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14713 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14714 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_223_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_3
  simp only [← c14712, ← c14713, ← c14714] at e_223_3
  have hr := e_223_3
  linear_combination hr

theorem publicBatchWrapper86_f4107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 19) = a (.wire 12 31) * a (.virt 2236) := by
  have c14715 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14716 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14717 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_223_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_4
  simp only [← c14715, ← c14716, ← c14717] at e_223_4
  have hr := e_223_4
  linear_combination hr

theorem publicBatchWrapper86_f4108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 23) = a (.wire 12 31) * a (.virt 2237) := by
  have c14718 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14719 := (publicBatchWrapper86_copies459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14720 := (publicBatchWrapper86_copies460 a h).1
  have e_223_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_5
  simp only [← c14718, ← c14719, ← c14720] at e_223_5
  have hr := e_223_5
  linear_combination hr

theorem publicBatchWrapper86_f4109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 27) = a (.wire 12 31) * a (.virt 2238) := by
  have c14721 := (publicBatchWrapper86_copies460 a h).2.1
  have c14722 := (publicBatchWrapper86_copies460 a h).2.2.1
  have c14723 := (publicBatchWrapper86_copies460 a h).2.2.2.1
  have e_223_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_6
  simp only [← c14721, ← c14722, ← c14723] at e_223_6
  have hr := e_223_6
  linear_combination hr

theorem publicBatchWrapper86_f4110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 31) = a (.wire 12 31) * a (.virt 2239) := by
  have c14724 := (publicBatchWrapper86_copies460 a h).2.2.2.2.1
  have c14725 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.1
  have c14726 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.1
  have e_223_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_7
  simp only [← c14724, ← c14725, ← c14726] at e_223_7
  have hr := e_223_7
  linear_combination hr

theorem publicBatchWrapper86_f4111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 35) = a (.wire 12 31) * a (.virt 2241) := by
  have c14727 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.1
  have c14728 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.1
  have c14729 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.1
  have e_223_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_8
  simp only [← c14727, ← c14728, ← c14729] at e_223_8
  have hr := e_223_8
  linear_combination hr

theorem publicBatchWrapper86_f4112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 39) = a (.wire 12 31) * a (.virt 2242) := by
  have c14730 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14731 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14732 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_223_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_9
  simp only [← c14730, ← c14731, ← c14732] at e_223_9
  have hr := e_223_9
  linear_combination hr

theorem publicBatchWrapper86_f4113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 43) = a (.wire 12 31) * a (.virt 2243) := by
  have c14733 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14734 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14735 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_223_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_10
  simp only [← c14733, ← c14734, ← c14735] at e_223_10
  have hr := e_223_10
  linear_combination hr

theorem publicBatchWrapper86_f4114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 47) = a (.wire 12 31) * a (.virt 2244) := by
  have c14736 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14737 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14738 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_223_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_11
  simp only [← c14736, ← c14737, ← c14738] at e_223_11
  have hr := e_223_11
  linear_combination hr

theorem publicBatchWrapper86_f4115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 51) = a (.wire 12 31) * a (.virt 2246) := by
  have c14739 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14740 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14741 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_223_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_12
  simp only [← c14739, ← c14740, ← c14741] at e_223_12
  have hr := e_223_12
  linear_combination hr

theorem publicBatchWrapper86_f4116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 55) = a (.wire 12 31) * a (.virt 2247) := by
  have c14742 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14743 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14744 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_223_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_13
  simp only [← c14742, ← c14743, ← c14744] at e_223_13
  have hr := e_223_13
  linear_combination hr

theorem publicBatchWrapper86_f4117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 59) = a (.wire 12 31) * a (.virt 2248) := by
  have c14745 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14746 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14747 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_223_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_14
  simp only [← c14745, ← c14746, ← c14747] at e_223_14
  have hr := e_223_14
  linear_combination hr

theorem publicBatchWrapper86_f4118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 63) = a (.wire 12 31) * a (.virt 2249) := by
  have c14748 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14749 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14750 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_223_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_15
  simp only [← c14748, ← c14749, ← c14750] at e_223_15
  have hr := e_223_15
  linear_combination hr

theorem publicBatchWrapper86_f4119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 67) = a (.wire 12 31) * a (.virt 2251) := by
  have c14751 := (publicBatchWrapper86_copies460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14752 := (publicBatchWrapper86_copies461 a h).1
  have c14753 := (publicBatchWrapper86_copies461 a h).2.1
  have e_223_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_16
  simp only [← c14751, ← c14752, ← c14753] at e_223_16
  have hr := e_223_16
  linear_combination hr

theorem publicBatchWrapper86_f4120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 71) = a (.wire 12 31) * a (.virt 2252) := by
  have c14754 := (publicBatchWrapper86_copies461 a h).2.2.1
  have c14755 := (publicBatchWrapper86_copies461 a h).2.2.2.1
  have c14756 := (publicBatchWrapper86_copies461 a h).2.2.2.2.1
  have e_223_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_17
  simp only [← c14754, ← c14755, ← c14756] at e_223_17
  have hr := e_223_17
  linear_combination hr

theorem publicBatchWrapper86_f4121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 75) = a (.wire 12 31) * a (.virt 2253) := by
  have c14757 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.1
  have c14758 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.1
  have c14759 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.1
  have e_223_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_18
  simp only [← c14757, ← c14758, ← c14759] at e_223_18
  have hr := e_223_18
  linear_combination hr

theorem publicBatchWrapper86_f4122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 223 79) = a (.wire 12 31) * a (.virt 2254) := by
  have c14760 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.1
  have c14761 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.1
  have c14762 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_223_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row223 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_223_19
  simp only [← c14760, ← c14761, ← c14762] at e_223_19
  have hr := e_223_19
  linear_combination hr

theorem publicBatchWrapper86_f4123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 3) = a (.wire 12 31) * a (.virt 2256) := by
  have c14763 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14764 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14765 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_224_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_0
  simp only [← c14763, ← c14764, ← c14765] at e_224_0
  have hr := e_224_0
  linear_combination hr

theorem publicBatchWrapper86_f4124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 7) = a (.wire 12 31) * a (.virt 2257) := by
  have c14766 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14767 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14768 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_224_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_1
  simp only [← c14766, ← c14767, ← c14768] at e_224_1
  have hr := e_224_1
  linear_combination hr

theorem publicBatchWrapper86_f4125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 11) = a (.wire 12 31) * a (.virt 2258) := by
  have c14769 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14770 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14771 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_224_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_2
  simp only [← c14769, ← c14770, ← c14771] at e_224_2
  have hr := e_224_2
  linear_combination hr

theorem publicBatchWrapper86_f4126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 15) = a (.wire 12 31) * a (.virt 2259) := by
  have c14772 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14773 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14774 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_224_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_3
  simp only [← c14772, ← c14773, ← c14774] at e_224_3
  have hr := e_224_3
  linear_combination hr

theorem publicBatchWrapper86_f4127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 19) = a (.wire 12 31) * a (.virt 2261) := by
  have c14775 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14776 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14777 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_224_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_4
  simp only [← c14775, ← c14776, ← c14777] at e_224_4
  have hr := e_224_4
  linear_combination hr

theorem publicBatchWrapper86_f4128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 23) = a (.wire 12 31) * a (.virt 2262) := by
  have c14778 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14779 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14780 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_224_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_5
  simp only [← c14778, ← c14779, ← c14780] at e_224_5
  have hr := e_224_5
  linear_combination hr

theorem publicBatchWrapper86_f4129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 27) = a (.wire 12 31) * a (.virt 2263) := by
  have c14781 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14782 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14783 := (publicBatchWrapper86_copies461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_224_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_6
  simp only [← c14781, ← c14782, ← c14783] at e_224_6
  have hr := e_224_6
  linear_combination hr

theorem publicBatchWrapper86_f4130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 31) = a (.wire 12 31) * a (.virt 2264) := by
  have c14784 := (publicBatchWrapper86_copies462 a h).1
  have c14785 := (publicBatchWrapper86_copies462 a h).2.1
  have c14786 := (publicBatchWrapper86_copies462 a h).2.2.1
  have e_224_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_7
  simp only [← c14784, ← c14785, ← c14786] at e_224_7
  have hr := e_224_7
  linear_combination hr

theorem publicBatchWrapper86_f4131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 35) = a (.wire 12 31) * a (.virt 2266) := by
  have c14787 := (publicBatchWrapper86_copies462 a h).2.2.2.1
  have c14788 := (publicBatchWrapper86_copies462 a h).2.2.2.2.1
  have c14789 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.1
  have e_224_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_8
  simp only [← c14787, ← c14788, ← c14789] at e_224_8
  have hr := e_224_8
  linear_combination hr

theorem publicBatchWrapper86_f4132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 39) = a (.wire 12 31) * a (.virt 2267) := by
  have c14790 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.1
  have c14791 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.1
  have c14792 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.1
  have e_224_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_9
  simp only [← c14790, ← c14791, ← c14792] at e_224_9
  have hr := e_224_9
  linear_combination hr

theorem publicBatchWrapper86_f4133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 43) = a (.wire 12 31) * a (.virt 2268) := by
  have c14793 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.1
  have c14794 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14795 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_224_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_10
  simp only [← c14793, ← c14794, ← c14795] at e_224_10
  have hr := e_224_10
  linear_combination hr

theorem publicBatchWrapper86_f4134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 47) = a (.wire 12 31) * a (.virt 2269) := by
  have c14796 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14797 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14798 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_224_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_11
  simp only [← c14796, ← c14797, ← c14798] at e_224_11
  have hr := e_224_11
  linear_combination hr

theorem publicBatchWrapper86_f4135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 51) = a (.wire 12 31) * a (.virt 2271) := by
  have c14799 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14800 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14801 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_224_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_12
  simp only [← c14799, ← c14800, ← c14801] at e_224_12
  have hr := e_224_12
  linear_combination hr

theorem publicBatchWrapper86_f4136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 55) = a (.wire 12 31) * a (.virt 2272) := by
  have c14802 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14803 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14804 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_224_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_13
  simp only [← c14802, ← c14803, ← c14804] at e_224_13
  have hr := e_224_13
  linear_combination hr

theorem publicBatchWrapper86_f4137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 59) = a (.wire 12 31) * a (.virt 2273) := by
  have c14805 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14806 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14807 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_224_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_14
  simp only [← c14805, ← c14806, ← c14807] at e_224_14
  have hr := e_224_14
  linear_combination hr

theorem publicBatchWrapper86_f4138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 63) = a (.wire 12 31) * a (.virt 2274) := by
  have c14808 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14809 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14810 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_224_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_15
  simp only [← c14808, ← c14809, ← c14810] at e_224_15
  have hr := e_224_15
  linear_combination hr

theorem publicBatchWrapper86_f4139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 67) = a (.wire 12 31) * a (.virt 2276) := by
  have c14811 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14812 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14813 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_224_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_16
  simp only [← c14811, ← c14812, ← c14813] at e_224_16
  have hr := e_224_16
  linear_combination hr

theorem publicBatchWrapper86_f4140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 71) = a (.wire 12 31) * a (.virt 2277) := by
  have c14814 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14815 := (publicBatchWrapper86_copies462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14816 := (publicBatchWrapper86_copies463 a h).1
  have e_224_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_17
  simp only [← c14814, ← c14815, ← c14816] at e_224_17
  have hr := e_224_17
  linear_combination hr

theorem publicBatchWrapper86_f4141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 75) = a (.wire 12 31) * a (.virt 2278) := by
  have c14817 := (publicBatchWrapper86_copies463 a h).2.1
  have c14818 := (publicBatchWrapper86_copies463 a h).2.2.1
  have c14819 := (publicBatchWrapper86_copies463 a h).2.2.2.1
  have e_224_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_18
  simp only [← c14817, ← c14818, ← c14819] at e_224_18
  have hr := e_224_18
  linear_combination hr

theorem publicBatchWrapper86_f4142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 224 79) = a (.wire 12 31) * a (.virt 2279) := by
  have c14820 := (publicBatchWrapper86_copies463 a h).2.2.2.2.1
  have c14821 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.1
  have c14822 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.1
  have e_224_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row224 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_224_19
  simp only [← c14820, ← c14821, ← c14822] at e_224_19
  have hr := e_224_19
  linear_combination hr

theorem publicBatchWrapper86_f4143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 3) = a (.wire 12 31) * a (.virt 2281) := by
  have c14823 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.1
  have c14824 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.1
  have c14825 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.1
  have e_225_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_0
  simp only [← c14823, ← c14824, ← c14825] at e_225_0
  have hr := e_225_0
  linear_combination hr

theorem publicBatchWrapper86_f4144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 7) = a (.wire 12 31) * a (.virt 2282) := by
  have c14826 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14827 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14828 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_225_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_1
  simp only [← c14826, ← c14827, ← c14828] at e_225_1
  have hr := e_225_1
  linear_combination hr

theorem publicBatchWrapper86_f4145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 11) = a (.wire 12 31) * a (.virt 2283) := by
  have c14829 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14830 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14831 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_225_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_2
  simp only [← c14829, ← c14830, ← c14831] at e_225_2
  have hr := e_225_2
  linear_combination hr

theorem publicBatchWrapper86_f4146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 15) = a (.wire 12 31) * a (.virt 2284) := by
  have c14832 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14833 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14834 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_225_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_3
  simp only [← c14832, ← c14833, ← c14834] at e_225_3
  have hr := e_225_3
  linear_combination hr

theorem publicBatchWrapper86_f4147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 19) = a (.wire 12 31) * a (.virt 2286) := by
  have c14835 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14836 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14837 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_225_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_4
  simp only [← c14835, ← c14836, ← c14837] at e_225_4
  have hr := e_225_4
  linear_combination hr

theorem publicBatchWrapper86_f4148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 23) = a (.wire 12 31) * a (.virt 2287) := by
  have c14838 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14839 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14840 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_225_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_5
  simp only [← c14838, ← c14839, ← c14840] at e_225_5
  have hr := e_225_5
  linear_combination hr

theorem publicBatchWrapper86_f4149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 27) = a (.wire 12 31) * a (.virt 2288) := by
  have c14841 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14842 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14843 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_225_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_6
  simp only [← c14841, ← c14842, ← c14843] at e_225_6
  have hr := e_225_6
  linear_combination hr

theorem publicBatchWrapper86_f4150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 31) = a (.wire 12 31) * a (.virt 2289) := by
  have c14844 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14845 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14846 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_225_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_7
  simp only [← c14844, ← c14845, ← c14846] at e_225_7
  have hr := e_225_7
  linear_combination hr

theorem publicBatchWrapper86_f4151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 35) = a (.wire 12 31) * a (.virt 2291) := by
  have c14847 := (publicBatchWrapper86_copies463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14848 := (publicBatchWrapper86_copies464 a h).1
  have c14849 := (publicBatchWrapper86_copies464 a h).2.1
  have e_225_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_8
  simp only [← c14847, ← c14848, ← c14849] at e_225_8
  have hr := e_225_8
  linear_combination hr

theorem publicBatchWrapper86_f4152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 39) = a (.wire 12 31) * a (.virt 2292) := by
  have c14850 := (publicBatchWrapper86_copies464 a h).2.2.1
  have c14851 := (publicBatchWrapper86_copies464 a h).2.2.2.1
  have c14852 := (publicBatchWrapper86_copies464 a h).2.2.2.2.1
  have e_225_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_9
  simp only [← c14850, ← c14851, ← c14852] at e_225_9
  have hr := e_225_9
  linear_combination hr

theorem publicBatchWrapper86_f4153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 43) = a (.wire 12 31) * a (.virt 2293) := by
  have c14853 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.1
  have c14854 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.1
  have c14855 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.1
  have e_225_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_10
  simp only [← c14853, ← c14854, ← c14855] at e_225_10
  have hr := e_225_10
  linear_combination hr

theorem publicBatchWrapper86_f4154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 47) = a (.wire 12 31) * a (.virt 2294) := by
  have c14856 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.1
  have c14857 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.1
  have c14858 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_225_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_11
  simp only [← c14856, ← c14857, ← c14858] at e_225_11
  have hr := e_225_11
  linear_combination hr

theorem publicBatchWrapper86_f4155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 51) = a (.wire 12 31) * a (.virt 2296) := by
  have c14859 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14860 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14861 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_225_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_12
  simp only [← c14859, ← c14860, ← c14861] at e_225_12
  have hr := e_225_12
  linear_combination hr

theorem publicBatchWrapper86_f4156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 55) = a (.wire 12 31) * a (.virt 2297) := by
  have c14862 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14863 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14864 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_225_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_13
  simp only [← c14862, ← c14863, ← c14864] at e_225_13
  have hr := e_225_13
  linear_combination hr

theorem publicBatchWrapper86_f4157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 59) = a (.wire 12 31) * a (.virt 2298) := by
  have c14865 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14866 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14867 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_225_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_14
  simp only [← c14865, ← c14866, ← c14867] at e_225_14
  have hr := e_225_14
  linear_combination hr

theorem publicBatchWrapper86_f4158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 63) = a (.wire 12 31) * a (.virt 2299) := by
  have c14868 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14869 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14870 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_225_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_15
  simp only [← c14868, ← c14869, ← c14870] at e_225_15
  have hr := e_225_15
  linear_combination hr

theorem publicBatchWrapper86_f4159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 67) = a (.wire 12 31) * a (.virt 2301) := by
  have c14871 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14872 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14873 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_225_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_16
  simp only [← c14871, ← c14872, ← c14873] at e_225_16
  have hr := e_225_16
  linear_combination hr

theorem publicBatchWrapper86_f4160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 71) = a (.wire 12 31) * a (.virt 2302) := by
  have c14874 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14875 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14876 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_225_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_17
  simp only [← c14874, ← c14875, ← c14876] at e_225_17
  have hr := e_225_17
  linear_combination hr

theorem publicBatchWrapper86_f4161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 75) = a (.wire 12 31) * a (.virt 2303) := by
  have c14877 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14878 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14879 := (publicBatchWrapper86_copies464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_225_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_18
  simp only [← c14877, ← c14878, ← c14879] at e_225_18
  have hr := e_225_18
  linear_combination hr

theorem publicBatchWrapper86_f4162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 225 79) = a (.wire 12 31) * a (.virt 2304) := by
  have c14880 := (publicBatchWrapper86_copies465 a h).1
  have c14881 := (publicBatchWrapper86_copies465 a h).2.1
  have c14882 := (publicBatchWrapper86_copies465 a h).2.2.1
  have e_225_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row225 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_225_19
  simp only [← c14880, ← c14881, ← c14882] at e_225_19
  have hr := e_225_19
  linear_combination hr

theorem publicBatchWrapper86_f4163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 3) = a (.wire 12 31) * a (.virt 2306) := by
  have c14883 := (publicBatchWrapper86_copies465 a h).2.2.2.1
  have c14884 := (publicBatchWrapper86_copies465 a h).2.2.2.2.1
  have c14885 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.1
  have e_226_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_0
  simp only [← c14883, ← c14884, ← c14885] at e_226_0
  have hr := e_226_0
  linear_combination hr

theorem publicBatchWrapper86_f4164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 7) = a (.wire 12 31) * a (.virt 2307) := by
  have c14886 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.1
  have c14887 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.1
  have c14888 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.1
  have e_226_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_1
  simp only [← c14886, ← c14887, ← c14888] at e_226_1
  have hr := e_226_1
  linear_combination hr

theorem publicBatchWrapper86_f4165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 11) = a (.wire 12 31) * a (.virt 2308) := by
  have c14889 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.1
  have c14890 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14891 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_226_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_2
  simp only [← c14889, ← c14890, ← c14891] at e_226_2
  have hr := e_226_2
  linear_combination hr

theorem publicBatchWrapper86_f4166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 15) = a (.wire 12 31) * a (.virt 2309) := by
  have c14892 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14893 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14894 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_226_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_3
  simp only [← c14892, ← c14893, ← c14894] at e_226_3
  have hr := e_226_3
  linear_combination hr

theorem publicBatchWrapper86_f4167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 19) = a (.wire 12 31) * a (.virt 2311) := by
  have c14895 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14896 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14897 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_226_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_4
  simp only [← c14895, ← c14896, ← c14897] at e_226_4
  have hr := e_226_4
  linear_combination hr

theorem publicBatchWrapper86_f4168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 23) = a (.wire 12 31) * a (.virt 2312) := by
  have c14898 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14899 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14900 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_226_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_5
  simp only [← c14898, ← c14899, ← c14900] at e_226_5
  have hr := e_226_5
  linear_combination hr

theorem publicBatchWrapper86_f4169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 27) = a (.wire 12 31) * a (.virt 2313) := by
  have c14901 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14902 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14903 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_226_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_6
  simp only [← c14901, ← c14902, ← c14903] at e_226_6
  have hr := e_226_6
  linear_combination hr

theorem publicBatchWrapper86_f4170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 31) = a (.wire 12 31) * a (.virt 2314) := by
  have c14904 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14905 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14906 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_226_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_7
  simp only [← c14904, ← c14905, ← c14906] at e_226_7
  have hr := e_226_7
  linear_combination hr

theorem publicBatchWrapper86_f4171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 35) = a (.wire 12 31) * a (.virt 2316) := by
  have c14907 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14908 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14909 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_226_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_8
  simp only [← c14907, ← c14908, ← c14909] at e_226_8
  have hr := e_226_8
  linear_combination hr

theorem publicBatchWrapper86_f4172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 39) = a (.wire 12 31) * a (.virt 2317) := by
  have c14910 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14911 := (publicBatchWrapper86_copies465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14912 := (publicBatchWrapper86_copies466 a h).1
  have e_226_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_9
  simp only [← c14910, ← c14911, ← c14912] at e_226_9
  have hr := e_226_9
  linear_combination hr

theorem publicBatchWrapper86_f4173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 43) = a (.wire 12 31) * a (.virt 2318) := by
  have c14913 := (publicBatchWrapper86_copies466 a h).2.1
  have c14914 := (publicBatchWrapper86_copies466 a h).2.2.1
  have c14915 := (publicBatchWrapper86_copies466 a h).2.2.2.1
  have e_226_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_10
  simp only [← c14913, ← c14914, ← c14915] at e_226_10
  have hr := e_226_10
  linear_combination hr

theorem publicBatchWrapper86_f4174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 47) = a (.wire 12 31) * a (.virt 2319) := by
  have c14916 := (publicBatchWrapper86_copies466 a h).2.2.2.2.1
  have c14917 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.1
  have c14918 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.1
  have e_226_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_11
  simp only [← c14916, ← c14917, ← c14918] at e_226_11
  have hr := e_226_11
  linear_combination hr

theorem publicBatchWrapper86_f4175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 51) = a (.wire 12 31) * a (.virt 2321) := by
  have c14919 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.1
  have c14920 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.1
  have c14921 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.1
  have e_226_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_12
  simp only [← c14919, ← c14920, ← c14921] at e_226_12
  have hr := e_226_12
  linear_combination hr

theorem publicBatchWrapper86_f4176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 55) = a (.wire 12 31) * a (.virt 2322) := by
  have c14922 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14923 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14924 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_226_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_13
  simp only [← c14922, ← c14923, ← c14924] at e_226_13
  have hr := e_226_13
  linear_combination hr

theorem publicBatchWrapper86_f4177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 59) = a (.wire 12 31) * a (.virt 2323) := by
  have c14925 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14926 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14927 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_226_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_14
  simp only [← c14925, ← c14926, ← c14927] at e_226_14
  have hr := e_226_14
  linear_combination hr

theorem publicBatchWrapper86_f4178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 63) = a (.wire 12 31) * a (.virt 2324) := by
  have c14928 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14929 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14930 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_226_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_15
  simp only [← c14928, ← c14929, ← c14930] at e_226_15
  have hr := e_226_15
  linear_combination hr

theorem publicBatchWrapper86_f4179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 67) = a (.wire 12 31) * a (.virt 2326) := by
  have c14931 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14932 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14933 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_226_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_16
  simp only [← c14931, ← c14932, ← c14933] at e_226_16
  have hr := e_226_16
  linear_combination hr

theorem publicBatchWrapper86_f4180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 71) = a (.wire 12 31) * a (.virt 2327) := by
  have c14934 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14935 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14936 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_226_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_17
  simp only [← c14934, ← c14935, ← c14936] at e_226_17
  have hr := e_226_17
  linear_combination hr

theorem publicBatchWrapper86_f4181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 75) = a (.wire 12 31) * a (.virt 2328) := by
  have c14937 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14938 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14939 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_226_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_18
  simp only [← c14937, ← c14938, ← c14939] at e_226_18
  have hr := e_226_18
  linear_combination hr

theorem publicBatchWrapper86_f4182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 226 79) = a (.wire 12 31) * a (.virt 2329) := by
  have c14940 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14941 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14942 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_226_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row226 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_226_19
  simp only [← c14940, ← c14941, ← c14942] at e_226_19
  have hr := e_226_19
  linear_combination hr

theorem publicBatchWrapper86_f4183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 3) = a (.wire 12 31) * a (.virt 2331) := by
  have c14943 := (publicBatchWrapper86_copies466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c14944 := (publicBatchWrapper86_copies467 a h).1
  have c14945 := (publicBatchWrapper86_copies467 a h).2.1
  have e_227_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_0
  simp only [← c14943, ← c14944, ← c14945] at e_227_0
  have hr := e_227_0
  linear_combination hr

theorem publicBatchWrapper86_f4184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 7) = a (.wire 12 31) * a (.virt 2332) := by
  have c14946 := (publicBatchWrapper86_copies467 a h).2.2.1
  have c14947 := (publicBatchWrapper86_copies467 a h).2.2.2.1
  have c14948 := (publicBatchWrapper86_copies467 a h).2.2.2.2.1
  have e_227_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_1
  simp only [← c14946, ← c14947, ← c14948] at e_227_1
  have hr := e_227_1
  linear_combination hr

theorem publicBatchWrapper86_f4185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 11) = a (.wire 12 31) * a (.virt 2333) := by
  have c14949 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.1
  have c14950 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.1
  have c14951 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.1
  have e_227_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_2
  simp only [← c14949, ← c14950, ← c14951] at e_227_2
  have hr := e_227_2
  linear_combination hr

theorem publicBatchWrapper86_f4186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 15) = a (.wire 12 31) * a (.virt 2334) := by
  have c14952 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.1
  have c14953 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.1
  have c14954 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_227_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_3
  simp only [← c14952, ← c14953, ← c14954] at e_227_3
  have hr := e_227_3
  linear_combination hr

theorem publicBatchWrapper86_f4187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 19) = a (.wire 12 31) * a (.virt 2336) := by
  have c14955 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c14956 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14957 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_227_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_4
  simp only [← c14955, ← c14956, ← c14957] at e_227_4
  have hr := e_227_4
  linear_combination hr

theorem publicBatchWrapper86_f4188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 23) = a (.wire 12 31) * a (.virt 2337) := by
  have c14958 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14959 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14960 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_227_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_5
  simp only [← c14958, ← c14959, ← c14960] at e_227_5
  have hr := e_227_5
  linear_combination hr

theorem publicBatchWrapper86_f4189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 27) = a (.wire 12 31) * a (.virt 2338) := by
  have c14961 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14962 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14963 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_227_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_6
  simp only [← c14961, ← c14962, ← c14963] at e_227_6
  have hr := e_227_6
  linear_combination hr

theorem publicBatchWrapper86_f4190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 31) = a (.wire 12 31) * a (.virt 2339) := by
  have c14964 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14965 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14966 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_227_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_7
  simp only [← c14964, ← c14965, ← c14966] at e_227_7
  have hr := e_227_7
  linear_combination hr

theorem publicBatchWrapper86_f4191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 35) = a (.wire 12 31) * a (.virt 2341) := by
  have c14967 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14968 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14969 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_227_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_8
  simp only [← c14967, ← c14968, ← c14969] at e_227_8
  have hr := e_227_8
  linear_combination hr

theorem publicBatchWrapper86_f4192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 39) = a (.wire 12 31) * a (.virt 2342) := by
  have c14970 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14971 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14972 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_227_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_9
  simp only [← c14970, ← c14971, ← c14972] at e_227_9
  have hr := e_227_9
  linear_combination hr

theorem publicBatchWrapper86_f4193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 43) = a (.wire 12 31) * a (.virt 2343) := by
  have c14973 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14974 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14975 := (publicBatchWrapper86_copies467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_227_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_10
  simp only [← c14973, ← c14974, ← c14975] at e_227_10
  have hr := e_227_10
  linear_combination hr

theorem publicBatchWrapper86_f4194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 47) = a (.wire 12 31) * a (.virt 2344) := by
  have c14976 := (publicBatchWrapper86_copies468 a h).1
  have c14977 := (publicBatchWrapper86_copies468 a h).2.1
  have c14978 := (publicBatchWrapper86_copies468 a h).2.2.1
  have e_227_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_11
  simp only [← c14976, ← c14977, ← c14978] at e_227_11
  have hr := e_227_11
  linear_combination hr

theorem publicBatchWrapper86_f4195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 51) = a (.wire 12 31) * a (.virt 2346) := by
  have c14979 := (publicBatchWrapper86_copies468 a h).2.2.2.1
  have c14980 := (publicBatchWrapper86_copies468 a h).2.2.2.2.1
  have c14981 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.1
  have e_227_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_12
  simp only [← c14979, ← c14980, ← c14981] at e_227_12
  have hr := e_227_12
  linear_combination hr

theorem publicBatchWrapper86_f4196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 55) = a (.wire 12 31) * a (.virt 2347) := by
  have c14982 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.1
  have c14983 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.1
  have c14984 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.1
  have e_227_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_13
  simp only [← c14982, ← c14983, ← c14984] at e_227_13
  have hr := e_227_13
  linear_combination hr

theorem publicBatchWrapper86_f4197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 59) = a (.wire 12 31) * a (.virt 2348) := by
  have c14985 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.1
  have c14986 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.1
  have c14987 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_227_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_14
  simp only [← c14985, ← c14986, ← c14987] at e_227_14
  have hr := e_227_14
  linear_combination hr

theorem publicBatchWrapper86_f4198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 63) = a (.wire 12 31) * a (.virt 2349) := by
  have c14988 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14989 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14990 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_227_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_15
  simp only [← c14988, ← c14989, ← c14990] at e_227_15
  have hr := e_227_15
  linear_combination hr

theorem publicBatchWrapper86_f4199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 67) = a (.wire 12 31) * a (.virt 2351) := by
  have c14991 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14992 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14993 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_227_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_16
  simp only [← c14991, ← c14992, ← c14993] at e_227_16
  have hr := e_227_16
  linear_combination hr

theorem publicBatchWrapper86_f4200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 71) = a (.wire 12 31) * a (.virt 2352) := by
  have c14994 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14995 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14996 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_227_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_17
  simp only [← c14994, ← c14995, ← c14996] at e_227_17
  have hr := e_227_17
  linear_combination hr

theorem publicBatchWrapper86_f4201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 75) = a (.wire 12 31) * a (.virt 2353) := by
  have c14997 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14998 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14999 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_227_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_18
  simp only [← c14997, ← c14998, ← c14999] at e_227_18
  have hr := e_227_18
  linear_combination hr

theorem publicBatchWrapper86_f4202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 227 79) = a (.wire 12 31) * a (.virt 2354) := by
  have c15000 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15001 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15002 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_227_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row227 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_227_19
  simp only [← c15000, ← c15001, ← c15002] at e_227_19
  have hr := e_227_19
  linear_combination hr

theorem publicBatchWrapper86_f4203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 3) = a (.wire 12 31) * a (.virt 2356) := by
  have c15003 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15004 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15005 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_228_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_0
  simp only [← c15003, ← c15004, ← c15005] at e_228_0
  have hr := e_228_0
  linear_combination hr

theorem publicBatchWrapper86_f4204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 7) = a (.wire 12 31) * a (.virt 2357) := by
  have c15006 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15007 := (publicBatchWrapper86_copies468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15008 := (publicBatchWrapper86_copies469 a h).1
  have e_228_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_1
  simp only [← c15006, ← c15007, ← c15008] at e_228_1
  have hr := e_228_1
  linear_combination hr

theorem publicBatchWrapper86_f4205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 11) = a (.wire 12 31) * a (.virt 2358) := by
  have c15009 := (publicBatchWrapper86_copies469 a h).2.1
  have c15010 := (publicBatchWrapper86_copies469 a h).2.2.1
  have c15011 := (publicBatchWrapper86_copies469 a h).2.2.2.1
  have e_228_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_2
  simp only [← c15009, ← c15010, ← c15011] at e_228_2
  have hr := e_228_2
  linear_combination hr

theorem publicBatchWrapper86_f4206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 15) = a (.wire 12 31) * a (.virt 2359) := by
  have c15012 := (publicBatchWrapper86_copies469 a h).2.2.2.2.1
  have c15013 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.1
  have c15014 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.1
  have e_228_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_3
  simp only [← c15012, ← c15013, ← c15014] at e_228_3
  have hr := e_228_3
  linear_combination hr

theorem publicBatchWrapper86_f4207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 19) = a (.wire 12 31) * a (.virt 2361) := by
  have c15015 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.1
  have c15016 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.1
  have c15017 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.1
  have e_228_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_4
  simp only [← c15015, ← c15016, ← c15017] at e_228_4
  have hr := e_228_4
  linear_combination hr

theorem publicBatchWrapper86_f4208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 23) = a (.wire 12 31) * a (.virt 2362) := by
  have c15018 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15019 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15020 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_228_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_5
  simp only [← c15018, ← c15019, ← c15020] at e_228_5
  have hr := e_228_5
  linear_combination hr

theorem publicBatchWrapper86_f4209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 27) = a (.wire 12 31) * a (.virt 2363) := by
  have c15021 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15022 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15023 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_228_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_6
  simp only [← c15021, ← c15022, ← c15023] at e_228_6
  have hr := e_228_6
  linear_combination hr

theorem publicBatchWrapper86_f4210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 31) = a (.wire 12 31) * a (.virt 2364) := by
  have c15024 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15025 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15026 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_228_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_7
  simp only [← c15024, ← c15025, ← c15026] at e_228_7
  have hr := e_228_7
  linear_combination hr

theorem publicBatchWrapper86_f4211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 35) = a (.wire 12 31) * a (.virt 2366) := by
  have c15027 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15028 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15029 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_228_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_8
  simp only [← c15027, ← c15028, ← c15029] at e_228_8
  have hr := e_228_8
  linear_combination hr

theorem publicBatchWrapper86_f4212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 39) = a (.wire 12 31) * a (.virt 2367) := by
  have c15030 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15031 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15032 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_228_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_9
  simp only [← c15030, ← c15031, ← c15032] at e_228_9
  have hr := e_228_9
  linear_combination hr

theorem publicBatchWrapper86_f4213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 43) = a (.wire 12 31) * a (.virt 2368) := by
  have c15033 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15034 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15035 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_228_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_10
  simp only [← c15033, ← c15034, ← c15035] at e_228_10
  have hr := e_228_10
  linear_combination hr

theorem publicBatchWrapper86_f4214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 47) = a (.wire 12 31) * a (.virt 2369) := by
  have c15036 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15037 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15038 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_228_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_11
  simp only [← c15036, ← c15037, ← c15038] at e_228_11
  have hr := e_228_11
  linear_combination hr

theorem publicBatchWrapper86_f4215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 51) = a (.wire 12 67) * a (.virt 2411) := by
  have c15039 := (publicBatchWrapper86_copies469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15040 := (publicBatchWrapper86_copies470 a h).1
  have c15041 := (publicBatchWrapper86_copies470 a h).2.1
  have e_228_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_12
  simp only [← c15039, ← c15040, ← c15041] at e_228_12
  have hr := e_228_12
  linear_combination hr

theorem publicBatchWrapper86_f4216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 55) = a (.wire 12 67) * a (.virt 2412) := by
  have c15042 := (publicBatchWrapper86_copies470 a h).2.2.1
  have c15043 := (publicBatchWrapper86_copies470 a h).2.2.2.1
  have c15044 := (publicBatchWrapper86_copies470 a h).2.2.2.2.1
  have e_228_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_13
  simp only [← c15042, ← c15043, ← c15044] at e_228_13
  have hr := e_228_13
  linear_combination hr

theorem publicBatchWrapper86_f4217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 59) = a (.wire 12 67) * a (.virt 2413) := by
  have c15045 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.1
  have c15046 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.1
  have c15047 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.1
  have e_228_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_14
  simp only [← c15045, ← c15046, ← c15047] at e_228_14
  have hr := e_228_14
  linear_combination hr

theorem publicBatchWrapper86_f4218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 63) = a (.wire 12 67) * a (.virt 2414) := by
  have c15048 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.1
  have c15049 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.1
  have c15050 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_228_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_15
  simp only [← c15048, ← c15049, ← c15050] at e_228_15
  have hr := e_228_15
  linear_combination hr

theorem publicBatchWrapper86_f4219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 67) = a (.wire 12 67) * a (.virt 2416) := by
  have c15051 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15052 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15053 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_228_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_16
  simp only [← c15051, ← c15052, ← c15053] at e_228_16
  have hr := e_228_16
  linear_combination hr

theorem publicBatchWrapper86_f4220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 71) = a (.wire 12 67) * a (.virt 2417) := by
  have c15054 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15055 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15056 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_228_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_17
  simp only [← c15054, ← c15055, ← c15056] at e_228_17
  have hr := e_228_17
  linear_combination hr

theorem publicBatchWrapper86_f4221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 75) = a (.wire 12 67) * a (.virt 2418) := by
  have c15057 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15058 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15059 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_228_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_18
  simp only [← c15057, ← c15058, ← c15059] at e_228_18
  have hr := e_228_18
  linear_combination hr

theorem publicBatchWrapper86_f4222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 228 79) = a (.wire 12 67) * a (.virt 2419) := by
  have c15060 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15061 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15062 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_228_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row228 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_228_19
  simp only [← c15060, ← c15061, ← c15062] at e_228_19
  have hr := e_228_19
  linear_combination hr

theorem publicBatchWrapper86_f4223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 3) = a (.wire 12 67) * a (.virt 2421) := by
  have c15063 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15064 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15065 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_229_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_0
  simp only [← c15063, ← c15064, ← c15065] at e_229_0
  have hr := e_229_0
  linear_combination hr

theorem publicBatchWrapper86_f4224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 7) = a (.wire 12 67) * a (.virt 2422) := by
  have c15066 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15067 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15068 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_229_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_1
  simp only [← c15066, ← c15067, ← c15068] at e_229_1
  have hr := e_229_1
  linear_combination hr

theorem publicBatchWrapper86_f4225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 11) = a (.wire 12 67) * a (.virt 2423) := by
  have c15069 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15070 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15071 := (publicBatchWrapper86_copies470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_229_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_2
  simp only [← c15069, ← c15070, ← c15071] at e_229_2
  have hr := e_229_2
  linear_combination hr

theorem publicBatchWrapper86_f4226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 15) = a (.wire 12 67) * a (.virt 2424) := by
  have c15072 := (publicBatchWrapper86_copies471 a h).1
  have c15073 := (publicBatchWrapper86_copies471 a h).2.1
  have c15074 := (publicBatchWrapper86_copies471 a h).2.2.1
  have e_229_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_3
  simp only [← c15072, ← c15073, ← c15074] at e_229_3
  have hr := e_229_3
  linear_combination hr

theorem publicBatchWrapper86_f4227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 19) = a (.wire 12 67) * a (.virt 2426) := by
  have c15075 := (publicBatchWrapper86_copies471 a h).2.2.2.1
  have c15076 := (publicBatchWrapper86_copies471 a h).2.2.2.2.1
  have c15077 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.1
  have e_229_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_4
  simp only [← c15075, ← c15076, ← c15077] at e_229_4
  have hr := e_229_4
  linear_combination hr

theorem publicBatchWrapper86_f4228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 23) = a (.wire 12 67) * a (.virt 2427) := by
  have c15078 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.1
  have c15079 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.1
  have c15080 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.1
  have e_229_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_5
  simp only [← c15078, ← c15079, ← c15080] at e_229_5
  have hr := e_229_5
  linear_combination hr

theorem publicBatchWrapper86_f4229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 27) = a (.wire 12 67) * a (.virt 2428) := by
  have c15081 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.1
  have c15082 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15083 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_229_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_6
  simp only [← c15081, ← c15082, ← c15083] at e_229_6
  have hr := e_229_6
  linear_combination hr

theorem publicBatchWrapper86_f4230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 31) = a (.wire 12 67) * a (.virt 2429) := by
  have c15084 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15085 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15086 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_229_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_7
  simp only [← c15084, ← c15085, ← c15086] at e_229_7
  have hr := e_229_7
  linear_combination hr

theorem publicBatchWrapper86_f4231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 35) = a (.wire 12 67) * a (.virt 2431) := by
  have c15087 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15088 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15089 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_229_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_8
  simp only [← c15087, ← c15088, ← c15089] at e_229_8
  have hr := e_229_8
  linear_combination hr

theorem publicBatchWrapper86_f4232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 39) = a (.wire 12 67) * a (.virt 2432) := by
  have c15090 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15091 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15092 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_229_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_9
  simp only [← c15090, ← c15091, ← c15092] at e_229_9
  have hr := e_229_9
  linear_combination hr

theorem publicBatchWrapper86_f4233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 43) = a (.wire 12 67) * a (.virt 2433) := by
  have c15093 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15094 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15095 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_229_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_10
  simp only [← c15093, ← c15094, ← c15095] at e_229_10
  have hr := e_229_10
  linear_combination hr

theorem publicBatchWrapper86_f4234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 47) = a (.wire 12 67) * a (.virt 2434) := by
  have c15096 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15097 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15098 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_229_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_11
  simp only [← c15096, ← c15097, ← c15098] at e_229_11
  have hr := e_229_11
  linear_combination hr

theorem publicBatchWrapper86_f4235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 51) = a (.wire 12 67) * a (.virt 2436) := by
  have c15099 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15100 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15101 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_229_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_12
  simp only [← c15099, ← c15100, ← c15101] at e_229_12
  have hr := e_229_12
  linear_combination hr

theorem publicBatchWrapper86_f4236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 55) = a (.wire 12 67) * a (.virt 2437) := by
  have c15102 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15103 := (publicBatchWrapper86_copies471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15104 := (publicBatchWrapper86_copies472 a h).1
  have e_229_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_13
  simp only [← c15102, ← c15103, ← c15104] at e_229_13
  have hr := e_229_13
  linear_combination hr

theorem publicBatchWrapper86_f4237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 59) = a (.wire 12 67) * a (.virt 2438) := by
  have c15105 := (publicBatchWrapper86_copies472 a h).2.1
  have c15106 := (publicBatchWrapper86_copies472 a h).2.2.1
  have c15107 := (publicBatchWrapper86_copies472 a h).2.2.2.1
  have e_229_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_14
  simp only [← c15105, ← c15106, ← c15107] at e_229_14
  have hr := e_229_14
  linear_combination hr

theorem publicBatchWrapper86_f4238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 63) = a (.wire 12 67) * a (.virt 2439) := by
  have c15108 := (publicBatchWrapper86_copies472 a h).2.2.2.2.1
  have c15109 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.1
  have c15110 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.1
  have e_229_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_15
  simp only [← c15108, ← c15109, ← c15110] at e_229_15
  have hr := e_229_15
  linear_combination hr

theorem publicBatchWrapper86_f4239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 67) = a (.wire 12 67) * a (.virt 2441) := by
  have c15111 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.1
  have c15112 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.1
  have c15113 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.1
  have e_229_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_16
  simp only [← c15111, ← c15112, ← c15113] at e_229_16
  have hr := e_229_16
  linear_combination hr

theorem publicBatchWrapper86_f4240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 71) = a (.wire 12 67) * a (.virt 2442) := by
  have c15114 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15115 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15116 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_229_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_17
  simp only [← c15114, ← c15115, ← c15116] at e_229_17
  have hr := e_229_17
  linear_combination hr

theorem publicBatchWrapper86_f4241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 75) = a (.wire 12 67) * a (.virt 2443) := by
  have c15117 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15118 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15119 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_229_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_18
  simp only [← c15117, ← c15118, ← c15119] at e_229_18
  have hr := e_229_18
  linear_combination hr

theorem publicBatchWrapper86_f4242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 229 79) = a (.wire 12 67) * a (.virt 2444) := by
  have c15120 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15121 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15122 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_229_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row229 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_229_19
  simp only [← c15120, ← c15121, ← c15122] at e_229_19
  have hr := e_229_19
  linear_combination hr

theorem publicBatchWrapper86_f4243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 3) = a (.wire 12 67) * a (.virt 2446) := by
  have c15123 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15124 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15125 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_230_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_0
  simp only [← c15123, ← c15124, ← c15125] at e_230_0
  have hr := e_230_0
  linear_combination hr

theorem publicBatchWrapper86_f4244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 7) = a (.wire 12 67) * a (.virt 2447) := by
  have c15126 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15127 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15128 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_230_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_1
  simp only [← c15126, ← c15127, ← c15128] at e_230_1
  have hr := e_230_1
  linear_combination hr

theorem publicBatchWrapper86_f4245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 11) = a (.wire 12 67) * a (.virt 2448) := by
  have c15129 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15130 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15131 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_230_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_2
  simp only [← c15129, ← c15130, ← c15131] at e_230_2
  have hr := e_230_2
  linear_combination hr

theorem publicBatchWrapper86_f4246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 15) = a (.wire 12 67) * a (.virt 2449) := by
  have c15132 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15133 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15134 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_230_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_3
  simp only [← c15132, ← c15133, ← c15134] at e_230_3
  have hr := e_230_3
  linear_combination hr

theorem publicBatchWrapper86_f4247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 19) = a (.wire 12 67) * a (.virt 2451) := by
  have c15135 := (publicBatchWrapper86_copies472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15136 := (publicBatchWrapper86_copies473 a h).1
  have c15137 := (publicBatchWrapper86_copies473 a h).2.1
  have e_230_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_4
  simp only [← c15135, ← c15136, ← c15137] at e_230_4
  have hr := e_230_4
  linear_combination hr

theorem publicBatchWrapper86_f4248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 23) = a (.wire 12 67) * a (.virt 2452) := by
  have c15138 := (publicBatchWrapper86_copies473 a h).2.2.1
  have c15139 := (publicBatchWrapper86_copies473 a h).2.2.2.1
  have c15140 := (publicBatchWrapper86_copies473 a h).2.2.2.2.1
  have e_230_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_5
  simp only [← c15138, ← c15139, ← c15140] at e_230_5
  have hr := e_230_5
  linear_combination hr

theorem publicBatchWrapper86_f4249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 27) = a (.wire 12 67) * a (.virt 2453) := by
  have c15141 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.1
  have c15142 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.1
  have c15143 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.1
  have e_230_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_6
  simp only [← c15141, ← c15142, ← c15143] at e_230_6
  have hr := e_230_6
  linear_combination hr

theorem publicBatchWrapper86_f4250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 31) = a (.wire 12 67) * a (.virt 2454) := by
  have c15144 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.1
  have c15145 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.1
  have c15146 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_230_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_7
  simp only [← c15144, ← c15145, ← c15146] at e_230_7
  have hr := e_230_7
  linear_combination hr

theorem publicBatchWrapper86_f4251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 35) = a (.wire 12 67) * a (.virt 2456) := by
  have c15147 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15148 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15149 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_230_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_8
  simp only [← c15147, ← c15148, ← c15149] at e_230_8
  have hr := e_230_8
  linear_combination hr

theorem publicBatchWrapper86_f4252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 39) = a (.wire 12 67) * a (.virt 2457) := by
  have c15150 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15151 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15152 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_230_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_9
  simp only [← c15150, ← c15151, ← c15152] at e_230_9
  have hr := e_230_9
  linear_combination hr

theorem publicBatchWrapper86_f4253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 43) = a (.wire 12 67) * a (.virt 2458) := by
  have c15153 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15154 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15155 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_230_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_10
  simp only [← c15153, ← c15154, ← c15155] at e_230_10
  have hr := e_230_10
  linear_combination hr

theorem publicBatchWrapper86_f4254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 47) = a (.wire 12 67) * a (.virt 2459) := by
  have c15156 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15157 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15158 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_230_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_11
  simp only [← c15156, ← c15157, ← c15158] at e_230_11
  have hr := e_230_11
  linear_combination hr

theorem publicBatchWrapper86_f4255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 51) = a (.wire 12 67) * a (.virt 2461) := by
  have c15159 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15160 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15161 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_230_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_12
  simp only [← c15159, ← c15160, ← c15161] at e_230_12
  have hr := e_230_12
  linear_combination hr

theorem publicBatchWrapper86_f4256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 55) = a (.wire 12 67) * a (.virt 2462) := by
  have c15162 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15163 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15164 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_230_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_13
  simp only [← c15162, ← c15163, ← c15164] at e_230_13
  have hr := e_230_13
  linear_combination hr

theorem publicBatchWrapper86_f4257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 59) = a (.wire 12 67) * a (.virt 2463) := by
  have c15165 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15166 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15167 := (publicBatchWrapper86_copies473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_230_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_14
  simp only [← c15165, ← c15166, ← c15167] at e_230_14
  have hr := e_230_14
  linear_combination hr

theorem publicBatchWrapper86_f4258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 63) = a (.wire 12 67) * a (.virt 2464) := by
  have c15168 := (publicBatchWrapper86_copies474 a h).1
  have c15169 := (publicBatchWrapper86_copies474 a h).2.1
  have c15170 := (publicBatchWrapper86_copies474 a h).2.2.1
  have e_230_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_15
  simp only [← c15168, ← c15169, ← c15170] at e_230_15
  have hr := e_230_15
  linear_combination hr

theorem publicBatchWrapper86_f4259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 67) = a (.wire 12 67) * a (.virt 2466) := by
  have c15171 := (publicBatchWrapper86_copies474 a h).2.2.2.1
  have c15172 := (publicBatchWrapper86_copies474 a h).2.2.2.2.1
  have c15173 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.1
  have e_230_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_16
  simp only [← c15171, ← c15172, ← c15173] at e_230_16
  have hr := e_230_16
  linear_combination hr

theorem publicBatchWrapper86_f4260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 71) = a (.wire 12 67) * a (.virt 2467) := by
  have c15174 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.1
  have c15175 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.1
  have c15176 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.1
  have e_230_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_17
  simp only [← c15174, ← c15175, ← c15176] at e_230_17
  have hr := e_230_17
  linear_combination hr

theorem publicBatchWrapper86_f4261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 75) = a (.wire 12 67) * a (.virt 2468) := by
  have c15177 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.1
  have c15178 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15179 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_230_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_18
  simp only [← c15177, ← c15178, ← c15179] at e_230_18
  have hr := e_230_18
  linear_combination hr

theorem publicBatchWrapper86_f4262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 230 79) = a (.wire 12 67) * a (.virt 2469) := by
  have c15180 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15181 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15182 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_230_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row230 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_230_19
  simp only [← c15180, ← c15181, ← c15182] at e_230_19
  have hr := e_230_19
  linear_combination hr

theorem publicBatchWrapper86_f4263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 3) = a (.wire 12 67) * a (.virt 2471) := by
  have c15183 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15184 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15185 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_231_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_0
  simp only [← c15183, ← c15184, ← c15185] at e_231_0
  have hr := e_231_0
  linear_combination hr

theorem publicBatchWrapper86_f4264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 7) = a (.wire 12 67) * a (.virt 2472) := by
  have c15186 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15187 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15188 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_231_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_1
  simp only [← c15186, ← c15187, ← c15188] at e_231_1
  have hr := e_231_1
  linear_combination hr

theorem publicBatchWrapper86_f4265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 11) = a (.wire 12 67) * a (.virt 2473) := by
  have c15189 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15190 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15191 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_231_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_2
  simp only [← c15189, ← c15190, ← c15191] at e_231_2
  have hr := e_231_2
  linear_combination hr

theorem publicBatchWrapper86_f4266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 15) = a (.wire 12 67) * a (.virt 2474) := by
  have c15192 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15193 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15194 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_231_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_3
  simp only [← c15192, ← c15193, ← c15194] at e_231_3
  have hr := e_231_3
  linear_combination hr

theorem publicBatchWrapper86_f4267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 19) = a (.wire 12 67) * a (.virt 2476) := by
  have c15195 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15196 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15197 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_231_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_4
  simp only [← c15195, ← c15196, ← c15197] at e_231_4
  have hr := e_231_4
  linear_combination hr

theorem publicBatchWrapper86_f4268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 23) = a (.wire 12 67) * a (.virt 2477) := by
  have c15198 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15199 := (publicBatchWrapper86_copies474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15200 := (publicBatchWrapper86_copies475 a h).1
  have e_231_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_5
  simp only [← c15198, ← c15199, ← c15200] at e_231_5
  have hr := e_231_5
  linear_combination hr

theorem publicBatchWrapper86_f4269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 27) = a (.wire 12 67) * a (.virt 2478) := by
  have c15201 := (publicBatchWrapper86_copies475 a h).2.1
  have c15202 := (publicBatchWrapper86_copies475 a h).2.2.1
  have c15203 := (publicBatchWrapper86_copies475 a h).2.2.2.1
  have e_231_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_6
  simp only [← c15201, ← c15202, ← c15203] at e_231_6
  have hr := e_231_6
  linear_combination hr

theorem publicBatchWrapper86_f4270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 31) = a (.wire 12 67) * a (.virt 2479) := by
  have c15204 := (publicBatchWrapper86_copies475 a h).2.2.2.2.1
  have c15205 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.1
  have c15206 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.1
  have e_231_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_7
  simp only [← c15204, ← c15205, ← c15206] at e_231_7
  have hr := e_231_7
  linear_combination hr

theorem publicBatchWrapper86_f4271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 35) = a (.wire 12 67) * a (.virt 2481) := by
  have c15207 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.1
  have c15208 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.1
  have c15209 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.1
  have e_231_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_8
  simp only [← c15207, ← c15208, ← c15209] at e_231_8
  have hr := e_231_8
  linear_combination hr

theorem publicBatchWrapper86_f4272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 39) = a (.wire 12 67) * a (.virt 2482) := by
  have c15210 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15211 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15212 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_231_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_9
  simp only [← c15210, ← c15211, ← c15212] at e_231_9
  have hr := e_231_9
  linear_combination hr

theorem publicBatchWrapper86_f4273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 43) = a (.wire 12 67) * a (.virt 2483) := by
  have c15213 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15214 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15215 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_231_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_10
  simp only [← c15213, ← c15214, ← c15215] at e_231_10
  have hr := e_231_10
  linear_combination hr

theorem publicBatchWrapper86_f4274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 47) = a (.wire 12 67) * a (.virt 2484) := by
  have c15216 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15217 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15218 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_231_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_11
  simp only [← c15216, ← c15217, ← c15218] at e_231_11
  have hr := e_231_11
  linear_combination hr

theorem publicBatchWrapper86_f4275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 51) = a (.wire 12 67) * a (.virt 2486) := by
  have c15219 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15220 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15221 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_231_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_12
  simp only [← c15219, ← c15220, ← c15221] at e_231_12
  have hr := e_231_12
  linear_combination hr

theorem publicBatchWrapper86_f4276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 55) = a (.wire 12 67) * a (.virt 2487) := by
  have c15222 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15223 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15224 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_231_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_13
  simp only [← c15222, ← c15223, ← c15224] at e_231_13
  have hr := e_231_13
  linear_combination hr

theorem publicBatchWrapper86_f4277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 59) = a (.wire 12 67) * a (.virt 2488) := by
  have c15225 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15226 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15227 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_231_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_14
  simp only [← c15225, ← c15226, ← c15227] at e_231_14
  have hr := e_231_14
  linear_combination hr

theorem publicBatchWrapper86_f4278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 63) = a (.wire 12 67) * a (.virt 2489) := by
  have c15228 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15229 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15230 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_231_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_15
  simp only [← c15228, ← c15229, ← c15230] at e_231_15
  have hr := e_231_15
  linear_combination hr

theorem publicBatchWrapper86_f4279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 67) = a (.wire 12 67) * a (.virt 2491) := by
  have c15231 := (publicBatchWrapper86_copies475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15232 := (publicBatchWrapper86_copies476 a h).1
  have c15233 := (publicBatchWrapper86_copies476 a h).2.1
  have e_231_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_16
  simp only [← c15231, ← c15232, ← c15233] at e_231_16
  have hr := e_231_16
  linear_combination hr

theorem publicBatchWrapper86_f4280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 71) = a (.wire 12 67) * a (.virt 2492) := by
  have c15234 := (publicBatchWrapper86_copies476 a h).2.2.1
  have c15235 := (publicBatchWrapper86_copies476 a h).2.2.2.1
  have c15236 := (publicBatchWrapper86_copies476 a h).2.2.2.2.1
  have e_231_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_17
  simp only [← c15234, ← c15235, ← c15236] at e_231_17
  have hr := e_231_17
  linear_combination hr

theorem publicBatchWrapper86_f4281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 75) = a (.wire 12 67) * a (.virt 2493) := by
  have c15237 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.1
  have c15238 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.1
  have c15239 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.1
  have e_231_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_18
  simp only [← c15237, ← c15238, ← c15239] at e_231_18
  have hr := e_231_18
  linear_combination hr

theorem publicBatchWrapper86_f4282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 231 79) = a (.wire 12 67) * a (.virt 2494) := by
  have c15240 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.1
  have c15241 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.1
  have c15242 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_231_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row231 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_231_19
  simp only [← c15240, ← c15241, ← c15242] at e_231_19
  have hr := e_231_19
  linear_combination hr

theorem publicBatchWrapper86_f4283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 3) = a (.wire 12 67) * a (.virt 2496) := by
  have c15243 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15244 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15245 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_232_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_0
  simp only [← c15243, ← c15244, ← c15245] at e_232_0
  have hr := e_232_0
  linear_combination hr

theorem publicBatchWrapper86_f4284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 7) = a (.wire 12 67) * a (.virt 2497) := by
  have c15246 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15247 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15248 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_232_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_1
  simp only [← c15246, ← c15247, ← c15248] at e_232_1
  have hr := e_232_1
  linear_combination hr

theorem publicBatchWrapper86_f4285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 11) = a (.wire 12 67) * a (.virt 2498) := by
  have c15249 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15250 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15251 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_232_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_2
  simp only [← c15249, ← c15250, ← c15251] at e_232_2
  have hr := e_232_2
  linear_combination hr

theorem publicBatchWrapper86_f4286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 15) = a (.wire 12 67) * a (.virt 2499) := by
  have c15252 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15253 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15254 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_232_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_3
  simp only [← c15252, ← c15253, ← c15254] at e_232_3
  have hr := e_232_3
  linear_combination hr

theorem publicBatchWrapper86_f4287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 19) = a (.wire 12 67) * a (.virt 2501) := by
  have c15255 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15256 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15257 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_232_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_4
  simp only [← c15255, ← c15256, ← c15257] at e_232_4
  have hr := e_232_4
  linear_combination hr

theorem publicBatchWrapper86_f4288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 23) = a (.wire 12 67) * a (.virt 2502) := by
  have c15258 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15259 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15260 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_232_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_5
  simp only [← c15258, ← c15259, ← c15260] at e_232_5
  have hr := e_232_5
  linear_combination hr

theorem publicBatchWrapper86_f4289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 27) = a (.wire 12 67) * a (.virt 2503) := by
  have c15261 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15262 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15263 := (publicBatchWrapper86_copies476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_232_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_6
  simp only [← c15261, ← c15262, ← c15263] at e_232_6
  have hr := e_232_6
  linear_combination hr

theorem publicBatchWrapper86_f4290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 31) = a (.wire 12 67) * a (.virt 2504) := by
  have c15264 := (publicBatchWrapper86_copies477 a h).1
  have c15265 := (publicBatchWrapper86_copies477 a h).2.1
  have c15266 := (publicBatchWrapper86_copies477 a h).2.2.1
  have e_232_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_7
  simp only [← c15264, ← c15265, ← c15266] at e_232_7
  have hr := e_232_7
  linear_combination hr

theorem publicBatchWrapper86_f4291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 35) = a (.wire 12 67) * a (.virt 2506) := by
  have c15267 := (publicBatchWrapper86_copies477 a h).2.2.2.1
  have c15268 := (publicBatchWrapper86_copies477 a h).2.2.2.2.1
  have c15269 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.1
  have e_232_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_8
  simp only [← c15267, ← c15268, ← c15269] at e_232_8
  have hr := e_232_8
  linear_combination hr

theorem publicBatchWrapper86_f4292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 39) = a (.wire 12 67) * a (.virt 2507) := by
  have c15270 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.1
  have c15271 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.1
  have c15272 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.1
  have e_232_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_9
  simp only [← c15270, ← c15271, ← c15272] at e_232_9
  have hr := e_232_9
  linear_combination hr

theorem publicBatchWrapper86_f4293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 43) = a (.wire 12 67) * a (.virt 2508) := by
  have c15273 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.1
  have c15274 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15275 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_232_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_10
  simp only [← c15273, ← c15274, ← c15275] at e_232_10
  have hr := e_232_10
  linear_combination hr

theorem publicBatchWrapper86_f4294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 47) = a (.wire 12 67) * a (.virt 2509) := by
  have c15276 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15277 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15278 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_232_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_11
  simp only [← c15276, ← c15277, ← c15278] at e_232_11
  have hr := e_232_11
  linear_combination hr

theorem publicBatchWrapper86_f4295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 51) = a (.wire 12 67) * a (.virt 2511) := by
  have c15279 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15280 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15281 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_232_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_12
  simp only [← c15279, ← c15280, ← c15281] at e_232_12
  have hr := e_232_12
  linear_combination hr

theorem publicBatchWrapper86_f4296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 55) = a (.wire 12 67) * a (.virt 2512) := by
  have c15282 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15283 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15284 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_232_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_13
  simp only [← c15282, ← c15283, ← c15284] at e_232_13
  have hr := e_232_13
  linear_combination hr

theorem publicBatchWrapper86_f4297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 59) = a (.wire 12 67) * a (.virt 2513) := by
  have c15285 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15286 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15287 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_232_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_14
  simp only [← c15285, ← c15286, ← c15287] at e_232_14
  have hr := e_232_14
  linear_combination hr

theorem publicBatchWrapper86_f4298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 63) = a (.wire 12 67) * a (.virt 2514) := by
  have c15288 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15289 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15290 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_232_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_15
  simp only [← c15288, ← c15289, ← c15290] at e_232_15
  have hr := e_232_15
  linear_combination hr

theorem publicBatchWrapper86_f4299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 67) = a (.wire 12 67) * a (.virt 2516) := by
  have c15291 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15292 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15293 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_232_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_16
  simp only [← c15291, ← c15292, ← c15293] at e_232_16
  have hr := e_232_16
  linear_combination hr

theorem publicBatchWrapper86_f4300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 71) = a (.wire 12 67) * a (.virt 2517) := by
  have c15294 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15295 := (publicBatchWrapper86_copies477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15296 := (publicBatchWrapper86_copies478 a h).1
  have e_232_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_17
  simp only [← c15294, ← c15295, ← c15296] at e_232_17
  have hr := e_232_17
  linear_combination hr

theorem publicBatchWrapper86_f4301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 75) = a (.wire 12 67) * a (.virt 2518) := by
  have c15297 := (publicBatchWrapper86_copies478 a h).2.1
  have c15298 := (publicBatchWrapper86_copies478 a h).2.2.1
  have c15299 := (publicBatchWrapper86_copies478 a h).2.2.2.1
  have e_232_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_18
  simp only [← c15297, ← c15298, ← c15299] at e_232_18
  have hr := e_232_18
  linear_combination hr

theorem publicBatchWrapper86_f4302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 232 79) = a (.wire 12 67) * a (.virt 2519) := by
  have c15300 := (publicBatchWrapper86_copies478 a h).2.2.2.2.1
  have c15301 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.1
  have c15302 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.1
  have e_232_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row232 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_232_19
  simp only [← c15300, ← c15301, ← c15302] at e_232_19
  have hr := e_232_19
  linear_combination hr

theorem publicBatchWrapper86_f4303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 3) = a (.wire 12 67) * a (.virt 2521) := by
  have c15303 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.1
  have c15304 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.1
  have c15305 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.1
  have e_233_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_0
  simp only [← c15303, ← c15304, ← c15305] at e_233_0
  have hr := e_233_0
  linear_combination hr

theorem publicBatchWrapper86_f4304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 7) = a (.wire 12 67) * a (.virt 2522) := by
  have c15306 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15307 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15308 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_233_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_1
  simp only [← c15306, ← c15307, ← c15308] at e_233_1
  have hr := e_233_1
  linear_combination hr

theorem publicBatchWrapper86_f4305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 11) = a (.wire 12 67) * a (.virt 2523) := by
  have c15309 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15310 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15311 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_233_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_2
  simp only [← c15309, ← c15310, ← c15311] at e_233_2
  have hr := e_233_2
  linear_combination hr

theorem publicBatchWrapper86_f4306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 15) = a (.wire 12 67) * a (.virt 2524) := by
  have c15312 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15313 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15314 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_233_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_3
  simp only [← c15312, ← c15313, ← c15314] at e_233_3
  have hr := e_233_3
  linear_combination hr

theorem publicBatchWrapper86_f4307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 19) = a (.wire 12 67) * a (.virt 2526) := by
  have c15315 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15316 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15317 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_233_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_4
  simp only [← c15315, ← c15316, ← c15317] at e_233_4
  have hr := e_233_4
  linear_combination hr

theorem publicBatchWrapper86_f4308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 23) = a (.wire 12 67) * a (.virt 2527) := by
  have c15318 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15319 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15320 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_233_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_5
  simp only [← c15318, ← c15319, ← c15320] at e_233_5
  have hr := e_233_5
  linear_combination hr

theorem publicBatchWrapper86_f4309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 27) = a (.wire 12 67) * a (.virt 2528) := by
  have c15321 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15322 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15323 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_233_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_6
  simp only [← c15321, ← c15322, ← c15323] at e_233_6
  have hr := e_233_6
  linear_combination hr

theorem publicBatchWrapper86_f4310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 31) = a (.wire 12 67) * a (.virt 2529) := by
  have c15324 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15325 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15326 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_233_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_7
  simp only [← c15324, ← c15325, ← c15326] at e_233_7
  have hr := e_233_7
  linear_combination hr

theorem publicBatchWrapper86_f4311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 35) = a (.wire 12 67) * a (.virt 2531) := by
  have c15327 := (publicBatchWrapper86_copies478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15328 := (publicBatchWrapper86_copies479 a h).1
  have c15329 := (publicBatchWrapper86_copies479 a h).2.1
  have e_233_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_8
  simp only [← c15327, ← c15328, ← c15329] at e_233_8
  have hr := e_233_8
  linear_combination hr

theorem publicBatchWrapper86_f4312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 39) = a (.wire 12 67) * a (.virt 2532) := by
  have c15330 := (publicBatchWrapper86_copies479 a h).2.2.1
  have c15331 := (publicBatchWrapper86_copies479 a h).2.2.2.1
  have c15332 := (publicBatchWrapper86_copies479 a h).2.2.2.2.1
  have e_233_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_9
  simp only [← c15330, ← c15331, ← c15332] at e_233_9
  have hr := e_233_9
  linear_combination hr

theorem publicBatchWrapper86_f4313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 43) = a (.wire 12 67) * a (.virt 2533) := by
  have c15333 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.1
  have c15334 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.1
  have c15335 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.1
  have e_233_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_10
  simp only [← c15333, ← c15334, ← c15335] at e_233_10
  have hr := e_233_10
  linear_combination hr

theorem publicBatchWrapper86_f4314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 47) = a (.wire 12 67) * a (.virt 2534) := by
  have c15336 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.1
  have c15337 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.1
  have c15338 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_233_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_11
  simp only [← c15336, ← c15337, ← c15338] at e_233_11
  have hr := e_233_11
  linear_combination hr

theorem publicBatchWrapper86_f4315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 51) = a (.wire 12 67) * a (.virt 2536) := by
  have c15339 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15340 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15341 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_233_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_12
  simp only [← c15339, ← c15340, ← c15341] at e_233_12
  have hr := e_233_12
  linear_combination hr

theorem publicBatchWrapper86_f4316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 55) = a (.wire 12 67) * a (.virt 2537) := by
  have c15342 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15343 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15344 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_233_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_13
  simp only [← c15342, ← c15343, ← c15344] at e_233_13
  have hr := e_233_13
  linear_combination hr

theorem publicBatchWrapper86_f4317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 59) = a (.wire 12 67) * a (.virt 2538) := by
  have c15345 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15346 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15347 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_233_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_14
  simp only [← c15345, ← c15346, ← c15347] at e_233_14
  have hr := e_233_14
  linear_combination hr

theorem publicBatchWrapper86_f4318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 63) = a (.wire 12 67) * a (.virt 2539) := by
  have c15348 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15349 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15350 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_233_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_15
  simp only [← c15348, ← c15349, ← c15350] at e_233_15
  have hr := e_233_15
  linear_combination hr

theorem publicBatchWrapper86_f4319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 67) = a (.wire 12 67) * a (.virt 2541) := by
  have c15351 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15352 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15353 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_233_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_16
  simp only [← c15351, ← c15352, ← c15353] at e_233_16
  have hr := e_233_16
  linear_combination hr

theorem publicBatchWrapper86_f4320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 71) = a (.wire 12 67) * a (.virt 2542) := by
  have c15354 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15355 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15356 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_233_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_17
  simp only [← c15354, ← c15355, ← c15356] at e_233_17
  have hr := e_233_17
  linear_combination hr

theorem publicBatchWrapper86_f4321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 75) = a (.wire 12 67) * a (.virt 2543) := by
  have c15357 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15358 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15359 := (publicBatchWrapper86_copies479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_233_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_18
  simp only [← c15357, ← c15358, ← c15359] at e_233_18
  have hr := e_233_18
  linear_combination hr

theorem publicBatchWrapper86_f4322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 233 79) = a (.wire 12 67) * a (.virt 2544) := by
  have c15360 := (publicBatchWrapper86_copies480 a h).1
  have c15361 := (publicBatchWrapper86_copies480 a h).2.1
  have c15362 := (publicBatchWrapper86_copies480 a h).2.2.1
  have e_233_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row233 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_233_19
  simp only [← c15360, ← c15361, ← c15362] at e_233_19
  have hr := e_233_19
  linear_combination hr

theorem publicBatchWrapper86_f4323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 3) = a (.wire 12 67) * a (.virt 2546) := by
  have c15363 := (publicBatchWrapper86_copies480 a h).2.2.2.1
  have c15364 := (publicBatchWrapper86_copies480 a h).2.2.2.2.1
  have c15365 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.1
  have e_234_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_0
  simp only [← c15363, ← c15364, ← c15365] at e_234_0
  have hr := e_234_0
  linear_combination hr

theorem publicBatchWrapper86_f4324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 7) = a (.wire 12 67) * a (.virt 2547) := by
  have c15366 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.1
  have c15367 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.1
  have c15368 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.1
  have e_234_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_1
  simp only [← c15366, ← c15367, ← c15368] at e_234_1
  have hr := e_234_1
  linear_combination hr

theorem publicBatchWrapper86_f4325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 11) = a (.wire 12 67) * a (.virt 2548) := by
  have c15369 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.1
  have c15370 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15371 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_234_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_2
  simp only [← c15369, ← c15370, ← c15371] at e_234_2
  have hr := e_234_2
  linear_combination hr

theorem publicBatchWrapper86_f4326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 15) = a (.wire 12 67) * a (.virt 2549) := by
  have c15372 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15373 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15374 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_234_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_3
  simp only [← c15372, ← c15373, ← c15374] at e_234_3
  have hr := e_234_3
  linear_combination hr

theorem publicBatchWrapper86_f4327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 19) = a (.wire 12 67) * a (.virt 2551) := by
  have c15375 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15376 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15377 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_234_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_4
  simp only [← c15375, ← c15376, ← c15377] at e_234_4
  have hr := e_234_4
  linear_combination hr

theorem publicBatchWrapper86_f4328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 23) = a (.wire 12 67) * a (.virt 2552) := by
  have c15378 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15379 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15380 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_234_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_5
  simp only [← c15378, ← c15379, ← c15380] at e_234_5
  have hr := e_234_5
  linear_combination hr

theorem publicBatchWrapper86_f4329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 27) = a (.wire 12 67) * a (.virt 2553) := by
  have c15381 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15382 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15383 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_234_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_6
  simp only [← c15381, ← c15382, ← c15383] at e_234_6
  have hr := e_234_6
  linear_combination hr

theorem publicBatchWrapper86_f4330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 31) = a (.wire 12 67) * a (.virt 2554) := by
  have c15384 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15385 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15386 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_234_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_7
  simp only [← c15384, ← c15385, ← c15386] at e_234_7
  have hr := e_234_7
  linear_combination hr

theorem publicBatchWrapper86_f4331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 35) = a (.wire 12 67) * a (.virt 2556) := by
  have c15387 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15388 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15389 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_234_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_8
  simp only [← c15387, ← c15388, ← c15389] at e_234_8
  have hr := e_234_8
  linear_combination hr

theorem publicBatchWrapper86_f4332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 39) = a (.wire 12 67) * a (.virt 2557) := by
  have c15390 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15391 := (publicBatchWrapper86_copies480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15392 := (publicBatchWrapper86_copies481 a h).1
  have e_234_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_9
  simp only [← c15390, ← c15391, ← c15392] at e_234_9
  have hr := e_234_9
  linear_combination hr

theorem publicBatchWrapper86_f4333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 43) = a (.wire 12 67) * a (.virt 2558) := by
  have c15393 := (publicBatchWrapper86_copies481 a h).2.1
  have c15394 := (publicBatchWrapper86_copies481 a h).2.2.1
  have c15395 := (publicBatchWrapper86_copies481 a h).2.2.2.1
  have e_234_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_10
  simp only [← c15393, ← c15394, ← c15395] at e_234_10
  have hr := e_234_10
  linear_combination hr

theorem publicBatchWrapper86_f4334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 47) = a (.wire 12 67) * a (.virt 2559) := by
  have c15396 := (publicBatchWrapper86_copies481 a h).2.2.2.2.1
  have c15397 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.1
  have c15398 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.1
  have e_234_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_11
  simp only [← c15396, ← c15397, ← c15398] at e_234_11
  have hr := e_234_11
  linear_combination hr

theorem publicBatchWrapper86_f4335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 51) = a (.wire 12 67) * a (.virt 2561) := by
  have c15399 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.1
  have c15400 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.1
  have c15401 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.1
  have e_234_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_12
  simp only [← c15399, ← c15400, ← c15401] at e_234_12
  have hr := e_234_12
  linear_combination hr

theorem publicBatchWrapper86_f4336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 55) = a (.wire 12 67) * a (.virt 2562) := by
  have c15402 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15403 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15404 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_234_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_13
  simp only [← c15402, ← c15403, ← c15404] at e_234_13
  have hr := e_234_13
  linear_combination hr

theorem publicBatchWrapper86_f4337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 59) = a (.wire 12 67) * a (.virt 2563) := by
  have c15405 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15406 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15407 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_234_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_14
  simp only [← c15405, ← c15406, ← c15407] at e_234_14
  have hr := e_234_14
  linear_combination hr

theorem publicBatchWrapper86_f4338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 63) = a (.wire 12 67) * a (.virt 2564) := by
  have c15408 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15409 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15410 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_234_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_15
  simp only [← c15408, ← c15409, ← c15410] at e_234_15
  have hr := e_234_15
  linear_combination hr

theorem publicBatchWrapper86_f4339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 67) = a (.wire 12 67) * a (.virt 2566) := by
  have c15411 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15412 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15413 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_234_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_16
  simp only [← c15411, ← c15412, ← c15413] at e_234_16
  have hr := e_234_16
  linear_combination hr

theorem publicBatchWrapper86_f4340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 71) = a (.wire 12 67) * a (.virt 2567) := by
  have c15414 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15415 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15416 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_234_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_17
  simp only [← c15414, ← c15415, ← c15416] at e_234_17
  have hr := e_234_17
  linear_combination hr

theorem publicBatchWrapper86_f4341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 75) = a (.wire 12 67) * a (.virt 2568) := by
  have c15417 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15418 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15419 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_234_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_18
  simp only [← c15417, ← c15418, ← c15419] at e_234_18
  have hr := e_234_18
  linear_combination hr

theorem publicBatchWrapper86_f4342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 234 79) = a (.wire 12 67) * a (.virt 2569) := by
  have c15420 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15421 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15422 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_234_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row234 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_234_19
  simp only [← c15420, ← c15421, ← c15422] at e_234_19
  have hr := e_234_19
  linear_combination hr

theorem publicBatchWrapper86_f4343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 3) = a (.wire 15 23) * a (.virt 2611) := by
  have c15423 := (publicBatchWrapper86_copies481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15424 := (publicBatchWrapper86_copies482 a h).1
  have c15425 := (publicBatchWrapper86_copies482 a h).2.1
  have e_235_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_0
  simp only [← c15423, ← c15424, ← c15425] at e_235_0
  have hr := e_235_0
  linear_combination hr

theorem publicBatchWrapper86_f4344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 7) = a (.wire 15 23) * a (.virt 2612) := by
  have c15426 := (publicBatchWrapper86_copies482 a h).2.2.1
  have c15427 := (publicBatchWrapper86_copies482 a h).2.2.2.1
  have c15428 := (publicBatchWrapper86_copies482 a h).2.2.2.2.1
  have e_235_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_1
  simp only [← c15426, ← c15427, ← c15428] at e_235_1
  have hr := e_235_1
  linear_combination hr

theorem publicBatchWrapper86_f4345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 11) = a (.wire 15 23) * a (.virt 2613) := by
  have c15429 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.1
  have c15430 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.1
  have c15431 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.1
  have e_235_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_2
  simp only [← c15429, ← c15430, ← c15431] at e_235_2
  have hr := e_235_2
  linear_combination hr

theorem publicBatchWrapper86_f4346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 15) = a (.wire 15 23) * a (.virt 2614) := by
  have c15432 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.1
  have c15433 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.1
  have c15434 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_235_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_3
  simp only [← c15432, ← c15433, ← c15434] at e_235_3
  have hr := e_235_3
  linear_combination hr

theorem publicBatchWrapper86_f4347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 19) = a (.wire 15 23) * a (.virt 2616) := by
  have c15435 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15436 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15437 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_235_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_4
  simp only [← c15435, ← c15436, ← c15437] at e_235_4
  have hr := e_235_4
  linear_combination hr

theorem publicBatchWrapper86_f4348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 23) = a (.wire 15 23) * a (.virt 2617) := by
  have c15438 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15439 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15440 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_235_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_5
  simp only [← c15438, ← c15439, ← c15440] at e_235_5
  have hr := e_235_5
  linear_combination hr

theorem publicBatchWrapper86_f4349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 27) = a (.wire 15 23) * a (.virt 2618) := by
  have c15441 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15442 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15443 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_235_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_6
  simp only [← c15441, ← c15442, ← c15443] at e_235_6
  have hr := e_235_6
  linear_combination hr

theorem publicBatchWrapper86_f4350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 31) = a (.wire 15 23) * a (.virt 2619) := by
  have c15444 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15445 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15446 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_235_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_7
  simp only [← c15444, ← c15445, ← c15446] at e_235_7
  have hr := e_235_7
  linear_combination hr

theorem publicBatchWrapper86_f4351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 35) = a (.wire 15 23) * a (.virt 2621) := by
  have c15447 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15448 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15449 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_235_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_8
  simp only [← c15447, ← c15448, ← c15449] at e_235_8
  have hr := e_235_8
  linear_combination hr

theorem publicBatchWrapper86_f4352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 39) = a (.wire 15 23) * a (.virt 2622) := by
  have c15450 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15451 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15452 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_235_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_9
  simp only [← c15450, ← c15451, ← c15452] at e_235_9
  have hr := e_235_9
  linear_combination hr

theorem publicBatchWrapper86_f4353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 43) = a (.wire 15 23) * a (.virt 2623) := by
  have c15453 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15454 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15455 := (publicBatchWrapper86_copies482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_235_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_10
  simp only [← c15453, ← c15454, ← c15455] at e_235_10
  have hr := e_235_10
  linear_combination hr

theorem publicBatchWrapper86_f4354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 47) = a (.wire 15 23) * a (.virt 2624) := by
  have c15456 := (publicBatchWrapper86_copies483 a h).1
  have c15457 := (publicBatchWrapper86_copies483 a h).2.1
  have c15458 := (publicBatchWrapper86_copies483 a h).2.2.1
  have e_235_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_11
  simp only [← c15456, ← c15457, ← c15458] at e_235_11
  have hr := e_235_11
  linear_combination hr

theorem publicBatchWrapper86_f4355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 51) = a (.wire 15 23) * a (.virt 2626) := by
  have c15459 := (publicBatchWrapper86_copies483 a h).2.2.2.1
  have c15460 := (publicBatchWrapper86_copies483 a h).2.2.2.2.1
  have c15461 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.1
  have e_235_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_12
  simp only [← c15459, ← c15460, ← c15461] at e_235_12
  have hr := e_235_12
  linear_combination hr

theorem publicBatchWrapper86_f4356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 55) = a (.wire 15 23) * a (.virt 2627) := by
  have c15462 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.1
  have c15463 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.1
  have c15464 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.1
  have e_235_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_13
  simp only [← c15462, ← c15463, ← c15464] at e_235_13
  have hr := e_235_13
  linear_combination hr

theorem publicBatchWrapper86_f4357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 59) = a (.wire 15 23) * a (.virt 2628) := by
  have c15465 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.1
  have c15466 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15467 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_235_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_14
  simp only [← c15465, ← c15466, ← c15467] at e_235_14
  have hr := e_235_14
  linear_combination hr

theorem publicBatchWrapper86_f4358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 63) = a (.wire 15 23) * a (.virt 2629) := by
  have c15468 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15469 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15470 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_235_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_15
  simp only [← c15468, ← c15469, ← c15470] at e_235_15
  have hr := e_235_15
  linear_combination hr

theorem publicBatchWrapper86_f4359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 67) = a (.wire 15 23) * a (.virt 2631) := by
  have c15471 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15472 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15473 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_235_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_16
  simp only [← c15471, ← c15472, ← c15473] at e_235_16
  have hr := e_235_16
  linear_combination hr

theorem publicBatchWrapper86_f4360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 71) = a (.wire 15 23) * a (.virt 2632) := by
  have c15474 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15475 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15476 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_235_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_17
  simp only [← c15474, ← c15475, ← c15476] at e_235_17
  have hr := e_235_17
  linear_combination hr

theorem publicBatchWrapper86_f4361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 75) = a (.wire 15 23) * a (.virt 2633) := by
  have c15477 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15478 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15479 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_235_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_18
  simp only [← c15477, ← c15478, ← c15479] at e_235_18
  have hr := e_235_18
  linear_combination hr

theorem publicBatchWrapper86_f4362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 235 79) = a (.wire 15 23) * a (.virt 2634) := by
  have c15480 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15481 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15482 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_235_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row235 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_235_19
  simp only [← c15480, ← c15481, ← c15482] at e_235_19
  have hr := e_235_19
  linear_combination hr

theorem publicBatchWrapper86_f4363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 3) = a (.wire 15 23) * a (.virt 2636) := by
  have c15483 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15484 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15485 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_236_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_0
  simp only [← c15483, ← c15484, ← c15485] at e_236_0
  have hr := e_236_0
  linear_combination hr

theorem publicBatchWrapper86_f4364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 7) = a (.wire 15 23) * a (.virt 2637) := by
  have c15486 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15487 := (publicBatchWrapper86_copies483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15488 := (publicBatchWrapper86_copies484 a h).1
  have e_236_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_1
  simp only [← c15486, ← c15487, ← c15488] at e_236_1
  have hr := e_236_1
  linear_combination hr

theorem publicBatchWrapper86_f4365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 11) = a (.wire 15 23) * a (.virt 2638) := by
  have c15489 := (publicBatchWrapper86_copies484 a h).2.1
  have c15490 := (publicBatchWrapper86_copies484 a h).2.2.1
  have c15491 := (publicBatchWrapper86_copies484 a h).2.2.2.1
  have e_236_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_2
  simp only [← c15489, ← c15490, ← c15491] at e_236_2
  have hr := e_236_2
  linear_combination hr

theorem publicBatchWrapper86_f4366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 15) = a (.wire 15 23) * a (.virt 2639) := by
  have c15492 := (publicBatchWrapper86_copies484 a h).2.2.2.2.1
  have c15493 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.1
  have c15494 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.1
  have e_236_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_3
  simp only [← c15492, ← c15493, ← c15494] at e_236_3
  have hr := e_236_3
  linear_combination hr

theorem publicBatchWrapper86_f4367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 19) = a (.wire 15 23) * a (.virt 2641) := by
  have c15495 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.1
  have c15496 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.1
  have c15497 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.1
  have e_236_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_4
  simp only [← c15495, ← c15496, ← c15497] at e_236_4
  have hr := e_236_4
  linear_combination hr

theorem publicBatchWrapper86_f4368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 23) = a (.wire 15 23) * a (.virt 2642) := by
  have c15498 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15499 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15500 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_236_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_5
  simp only [← c15498, ← c15499, ← c15500] at e_236_5
  have hr := e_236_5
  linear_combination hr

theorem publicBatchWrapper86_f4369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 27) = a (.wire 15 23) * a (.virt 2643) := by
  have c15501 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15502 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15503 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_236_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_6
  simp only [← c15501, ← c15502, ← c15503] at e_236_6
  have hr := e_236_6
  linear_combination hr

theorem publicBatchWrapper86_f4370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 31) = a (.wire 15 23) * a (.virt 2644) := by
  have c15504 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15505 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15506 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_236_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_7
  simp only [← c15504, ← c15505, ← c15506] at e_236_7
  have hr := e_236_7
  linear_combination hr

theorem publicBatchWrapper86_f4371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 35) = a (.wire 15 23) * a (.virt 2646) := by
  have c15507 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15508 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15509 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_236_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_8
  simp only [← c15507, ← c15508, ← c15509] at e_236_8
  have hr := e_236_8
  linear_combination hr

theorem publicBatchWrapper86_f4372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 39) = a (.wire 15 23) * a (.virt 2647) := by
  have c15510 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15511 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15512 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_236_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_9
  simp only [← c15510, ← c15511, ← c15512] at e_236_9
  have hr := e_236_9
  linear_combination hr

theorem publicBatchWrapper86_f4373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 43) = a (.wire 15 23) * a (.virt 2648) := by
  have c15513 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15514 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15515 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_236_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_10
  simp only [← c15513, ← c15514, ← c15515] at e_236_10
  have hr := e_236_10
  linear_combination hr

theorem publicBatchWrapper86_f4374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 47) = a (.wire 15 23) * a (.virt 2649) := by
  have c15516 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15517 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15518 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_236_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_11
  simp only [← c15516, ← c15517, ← c15518] at e_236_11
  have hr := e_236_11
  linear_combination hr

theorem publicBatchWrapper86_f4375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 51) = a (.wire 15 23) * a (.virt 2651) := by
  have c15519 := (publicBatchWrapper86_copies484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15520 := (publicBatchWrapper86_copies485 a h).1
  have c15521 := (publicBatchWrapper86_copies485 a h).2.1
  have e_236_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_12
  simp only [← c15519, ← c15520, ← c15521] at e_236_12
  have hr := e_236_12
  linear_combination hr

theorem publicBatchWrapper86_f4376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 55) = a (.wire 15 23) * a (.virt 2652) := by
  have c15522 := (publicBatchWrapper86_copies485 a h).2.2.1
  have c15523 := (publicBatchWrapper86_copies485 a h).2.2.2.1
  have c15524 := (publicBatchWrapper86_copies485 a h).2.2.2.2.1
  have e_236_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_13
  simp only [← c15522, ← c15523, ← c15524] at e_236_13
  have hr := e_236_13
  linear_combination hr

theorem publicBatchWrapper86_f4377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 59) = a (.wire 15 23) * a (.virt 2653) := by
  have c15525 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.1
  have c15526 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.1
  have c15527 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.1
  have e_236_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_14
  simp only [← c15525, ← c15526, ← c15527] at e_236_14
  have hr := e_236_14
  linear_combination hr

theorem publicBatchWrapper86_f4378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 63) = a (.wire 15 23) * a (.virt 2654) := by
  have c15528 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.1
  have c15529 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.1
  have c15530 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_236_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_15
  simp only [← c15528, ← c15529, ← c15530] at e_236_15
  have hr := e_236_15
  linear_combination hr

theorem publicBatchWrapper86_f4379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 67) = a (.wire 15 23) * a (.virt 2656) := by
  have c15531 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15532 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15533 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_236_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_16
  simp only [← c15531, ← c15532, ← c15533] at e_236_16
  have hr := e_236_16
  linear_combination hr

theorem publicBatchWrapper86_f4380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 71) = a (.wire 15 23) * a (.virt 2657) := by
  have c15534 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15535 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15536 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_236_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_17
  simp only [← c15534, ← c15535, ← c15536] at e_236_17
  have hr := e_236_17
  linear_combination hr

theorem publicBatchWrapper86_f4381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 75) = a (.wire 15 23) * a (.virt 2658) := by
  have c15537 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15538 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15539 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_236_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_18
  simp only [← c15537, ← c15538, ← c15539] at e_236_18
  have hr := e_236_18
  linear_combination hr

theorem publicBatchWrapper86_f4382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 236 79) = a (.wire 15 23) * a (.virt 2659) := by
  have c15540 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15541 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15542 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_236_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row236 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_236_19
  simp only [← c15540, ← c15541, ← c15542] at e_236_19
  have hr := e_236_19
  linear_combination hr

theorem publicBatchWrapper86_f4383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 3) = a (.wire 15 23) * a (.virt 2661) := by
  have c15543 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15544 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15545 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_237_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_0
  simp only [← c15543, ← c15544, ← c15545] at e_237_0
  have hr := e_237_0
  linear_combination hr

theorem publicBatchWrapper86_f4384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 7) = a (.wire 15 23) * a (.virt 2662) := by
  have c15546 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15547 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15548 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_237_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_1
  simp only [← c15546, ← c15547, ← c15548] at e_237_1
  have hr := e_237_1
  linear_combination hr

theorem publicBatchWrapper86_f4385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 11) = a (.wire 15 23) * a (.virt 2663) := by
  have c15549 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15550 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15551 := (publicBatchWrapper86_copies485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_237_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_2
  simp only [← c15549, ← c15550, ← c15551] at e_237_2
  have hr := e_237_2
  linear_combination hr

theorem publicBatchWrapper86_f4386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 15) = a (.wire 15 23) * a (.virt 2664) := by
  have c15552 := (publicBatchWrapper86_copies486 a h).1
  have c15553 := (publicBatchWrapper86_copies486 a h).2.1
  have c15554 := (publicBatchWrapper86_copies486 a h).2.2.1
  have e_237_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_3
  simp only [← c15552, ← c15553, ← c15554] at e_237_3
  have hr := e_237_3
  linear_combination hr

theorem publicBatchWrapper86_f4387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 19) = a (.wire 15 23) * a (.virt 2666) := by
  have c15555 := (publicBatchWrapper86_copies486 a h).2.2.2.1
  have c15556 := (publicBatchWrapper86_copies486 a h).2.2.2.2.1
  have c15557 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.1
  have e_237_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_4
  simp only [← c15555, ← c15556, ← c15557] at e_237_4
  have hr := e_237_4
  linear_combination hr

theorem publicBatchWrapper86_f4388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 23) = a (.wire 15 23) * a (.virt 2667) := by
  have c15558 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.1
  have c15559 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.1
  have c15560 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.1
  have e_237_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_5
  simp only [← c15558, ← c15559, ← c15560] at e_237_5
  have hr := e_237_5
  linear_combination hr

theorem publicBatchWrapper86_f4389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 27) = a (.wire 15 23) * a (.virt 2668) := by
  have c15561 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.1
  have c15562 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15563 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_237_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_6
  simp only [← c15561, ← c15562, ← c15563] at e_237_6
  have hr := e_237_6
  linear_combination hr

theorem publicBatchWrapper86_f4390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 31) = a (.wire 15 23) * a (.virt 2669) := by
  have c15564 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15565 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15566 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_237_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_7
  simp only [← c15564, ← c15565, ← c15566] at e_237_7
  have hr := e_237_7
  linear_combination hr

theorem publicBatchWrapper86_f4391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 35) = a (.wire 15 23) * a (.virt 2671) := by
  have c15567 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15568 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15569 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_237_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_8
  simp only [← c15567, ← c15568, ← c15569] at e_237_8
  have hr := e_237_8
  linear_combination hr

theorem publicBatchWrapper86_f4392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 39) = a (.wire 15 23) * a (.virt 2672) := by
  have c15570 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15571 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15572 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_237_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_9
  simp only [← c15570, ← c15571, ← c15572] at e_237_9
  have hr := e_237_9
  linear_combination hr

theorem publicBatchWrapper86_f4393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 43) = a (.wire 15 23) * a (.virt 2673) := by
  have c15573 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15574 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15575 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_237_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_10
  simp only [← c15573, ← c15574, ← c15575] at e_237_10
  have hr := e_237_10
  linear_combination hr

theorem publicBatchWrapper86_f4394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 47) = a (.wire 15 23) * a (.virt 2674) := by
  have c15576 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15577 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15578 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_237_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_11
  simp only [← c15576, ← c15577, ← c15578] at e_237_11
  have hr := e_237_11
  linear_combination hr

theorem publicBatchWrapper86_f4395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 51) = a (.wire 15 23) * a (.virt 2676) := by
  have c15579 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15580 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15581 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_237_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_12
  simp only [← c15579, ← c15580, ← c15581] at e_237_12
  have hr := e_237_12
  linear_combination hr

theorem publicBatchWrapper86_f4396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 55) = a (.wire 15 23) * a (.virt 2677) := by
  have c15582 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15583 := (publicBatchWrapper86_copies486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15584 := (publicBatchWrapper86_copies487 a h).1
  have e_237_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_13
  simp only [← c15582, ← c15583, ← c15584] at e_237_13
  have hr := e_237_13
  linear_combination hr

theorem publicBatchWrapper86_f4397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 59) = a (.wire 15 23) * a (.virt 2678) := by
  have c15585 := (publicBatchWrapper86_copies487 a h).2.1
  have c15586 := (publicBatchWrapper86_copies487 a h).2.2.1
  have c15587 := (publicBatchWrapper86_copies487 a h).2.2.2.1
  have e_237_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_14
  simp only [← c15585, ← c15586, ← c15587] at e_237_14
  have hr := e_237_14
  linear_combination hr

theorem publicBatchWrapper86_f4398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 63) = a (.wire 15 23) * a (.virt 2679) := by
  have c15588 := (publicBatchWrapper86_copies487 a h).2.2.2.2.1
  have c15589 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.1
  have c15590 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.1
  have e_237_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_15
  simp only [← c15588, ← c15589, ← c15590] at e_237_15
  have hr := e_237_15
  linear_combination hr

theorem publicBatchWrapper86_f4399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 67) = a (.wire 15 23) * a (.virt 2681) := by
  have c15591 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.1
  have c15592 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.1
  have c15593 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.1
  have e_237_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_16
  simp only [← c15591, ← c15592, ← c15593] at e_237_16
  have hr := e_237_16
  linear_combination hr

theorem publicBatchWrapper86_f4400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 71) = a (.wire 15 23) * a (.virt 2682) := by
  have c15594 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15595 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15596 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_237_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_17
  simp only [← c15594, ← c15595, ← c15596] at e_237_17
  have hr := e_237_17
  linear_combination hr

theorem publicBatchWrapper86_f4401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 75) = a (.wire 15 23) * a (.virt 2683) := by
  have c15597 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15598 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15599 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_237_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_18
  simp only [← c15597, ← c15598, ← c15599] at e_237_18
  have hr := e_237_18
  linear_combination hr

theorem publicBatchWrapper86_f4402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 237 79) = a (.wire 15 23) * a (.virt 2684) := by
  have c15600 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15601 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15602 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_237_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row237 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_237_19
  simp only [← c15600, ← c15601, ← c15602] at e_237_19
  have hr := e_237_19
  linear_combination hr

theorem publicBatchWrapper86_f4403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 3) = a (.wire 15 23) * a (.virt 2686) := by
  have c15603 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15604 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15605 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_238_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_0
  simp only [← c15603, ← c15604, ← c15605] at e_238_0
  have hr := e_238_0
  linear_combination hr

theorem publicBatchWrapper86_f4404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 7) = a (.wire 15 23) * a (.virt 2687) := by
  have c15606 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15607 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15608 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_238_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_1
  simp only [← c15606, ← c15607, ← c15608] at e_238_1
  have hr := e_238_1
  linear_combination hr

theorem publicBatchWrapper86_f4405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 11) = a (.wire 15 23) * a (.virt 2688) := by
  have c15609 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15610 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15611 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_238_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_2
  simp only [← c15609, ← c15610, ← c15611] at e_238_2
  have hr := e_238_2
  linear_combination hr

theorem publicBatchWrapper86_f4406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 15) = a (.wire 15 23) * a (.virt 2689) := by
  have c15612 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15613 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15614 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_238_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_3
  simp only [← c15612, ← c15613, ← c15614] at e_238_3
  have hr := e_238_3
  linear_combination hr

theorem publicBatchWrapper86_f4407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 19) = a (.wire 15 23) * a (.virt 2691) := by
  have c15615 := (publicBatchWrapper86_copies487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15616 := (publicBatchWrapper86_copies488 a h).1
  have c15617 := (publicBatchWrapper86_copies488 a h).2.1
  have e_238_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_4
  simp only [← c15615, ← c15616, ← c15617] at e_238_4
  have hr := e_238_4
  linear_combination hr

theorem publicBatchWrapper86_f4408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 23) = a (.wire 15 23) * a (.virt 2692) := by
  have c15618 := (publicBatchWrapper86_copies488 a h).2.2.1
  have c15619 := (publicBatchWrapper86_copies488 a h).2.2.2.1
  have c15620 := (publicBatchWrapper86_copies488 a h).2.2.2.2.1
  have e_238_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_5
  simp only [← c15618, ← c15619, ← c15620] at e_238_5
  have hr := e_238_5
  linear_combination hr

theorem publicBatchWrapper86_f4409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 27) = a (.wire 15 23) * a (.virt 2693) := by
  have c15621 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.1
  have c15622 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.1
  have c15623 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.1
  have e_238_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_6
  simp only [← c15621, ← c15622, ← c15623] at e_238_6
  have hr := e_238_6
  linear_combination hr

theorem publicBatchWrapper86_f4410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 31) = a (.wire 15 23) * a (.virt 2694) := by
  have c15624 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.1
  have c15625 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.1
  have c15626 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_238_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_7
  simp only [← c15624, ← c15625, ← c15626] at e_238_7
  have hr := e_238_7
  linear_combination hr

theorem publicBatchWrapper86_f4411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 35) = a (.wire 15 23) * a (.virt 2696) := by
  have c15627 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15628 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15629 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_238_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_8
  simp only [← c15627, ← c15628, ← c15629] at e_238_8
  have hr := e_238_8
  linear_combination hr

theorem publicBatchWrapper86_f4412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 39) = a (.wire 15 23) * a (.virt 2697) := by
  have c15630 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15631 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15632 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_238_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_9
  simp only [← c15630, ← c15631, ← c15632] at e_238_9
  have hr := e_238_9
  linear_combination hr

theorem publicBatchWrapper86_f4413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 43) = a (.wire 15 23) * a (.virt 2698) := by
  have c15633 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15634 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15635 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_238_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_10
  simp only [← c15633, ← c15634, ← c15635] at e_238_10
  have hr := e_238_10
  linear_combination hr

theorem publicBatchWrapper86_f4414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 47) = a (.wire 15 23) * a (.virt 2699) := by
  have c15636 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15637 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15638 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_238_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_11
  simp only [← c15636, ← c15637, ← c15638] at e_238_11
  have hr := e_238_11
  linear_combination hr

theorem publicBatchWrapper86_f4415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 51) = a (.wire 15 23) * a (.virt 2701) := by
  have c15639 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15640 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15641 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_238_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_12
  simp only [← c15639, ← c15640, ← c15641] at e_238_12
  have hr := e_238_12
  linear_combination hr

theorem publicBatchWrapper86_f4416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 55) = a (.wire 15 23) * a (.virt 2702) := by
  have c15642 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15643 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15644 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_238_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_13
  simp only [← c15642, ← c15643, ← c15644] at e_238_13
  have hr := e_238_13
  linear_combination hr

theorem publicBatchWrapper86_f4417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 59) = a (.wire 15 23) * a (.virt 2703) := by
  have c15645 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15646 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15647 := (publicBatchWrapper86_copies488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_238_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_14
  simp only [← c15645, ← c15646, ← c15647] at e_238_14
  have hr := e_238_14
  linear_combination hr

theorem publicBatchWrapper86_f4418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 63) = a (.wire 15 23) * a (.virt 2704) := by
  have c15648 := (publicBatchWrapper86_copies489 a h).1
  have c15649 := (publicBatchWrapper86_copies489 a h).2.1
  have c15650 := (publicBatchWrapper86_copies489 a h).2.2.1
  have e_238_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_15
  simp only [← c15648, ← c15649, ← c15650] at e_238_15
  have hr := e_238_15
  linear_combination hr

theorem publicBatchWrapper86_f4419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 67) = a (.wire 15 23) * a (.virt 2706) := by
  have c15651 := (publicBatchWrapper86_copies489 a h).2.2.2.1
  have c15652 := (publicBatchWrapper86_copies489 a h).2.2.2.2.1
  have c15653 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.1
  have e_238_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_16
  simp only [← c15651, ← c15652, ← c15653] at e_238_16
  have hr := e_238_16
  linear_combination hr

theorem publicBatchWrapper86_f4420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 71) = a (.wire 15 23) * a (.virt 2707) := by
  have c15654 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.1
  have c15655 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.1
  have c15656 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.1
  have e_238_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_17
  simp only [← c15654, ← c15655, ← c15656] at e_238_17
  have hr := e_238_17
  linear_combination hr

theorem publicBatchWrapper86_f4421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 75) = a (.wire 15 23) * a (.virt 2708) := by
  have c15657 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.1
  have c15658 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15659 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_238_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_18
  simp only [← c15657, ← c15658, ← c15659] at e_238_18
  have hr := e_238_18
  linear_combination hr

theorem publicBatchWrapper86_f4422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 238 79) = a (.wire 15 23) * a (.virt 2709) := by
  have c15660 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15661 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15662 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_238_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row238 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_238_19
  simp only [← c15660, ← c15661, ← c15662] at e_238_19
  have hr := e_238_19
  linear_combination hr

theorem publicBatchWrapper86_f4423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 3) = a (.wire 15 23) * a (.virt 2711) := by
  have c15663 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15664 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15665 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_239_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_0
  simp only [← c15663, ← c15664, ← c15665] at e_239_0
  have hr := e_239_0
  linear_combination hr

theorem publicBatchWrapper86_f4424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 7) = a (.wire 15 23) * a (.virt 2712) := by
  have c15666 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15667 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15668 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_239_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_1
  simp only [← c15666, ← c15667, ← c15668] at e_239_1
  have hr := e_239_1
  linear_combination hr

theorem publicBatchWrapper86_f4425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 11) = a (.wire 15 23) * a (.virt 2713) := by
  have c15669 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15670 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15671 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_239_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_2
  simp only [← c15669, ← c15670, ← c15671] at e_239_2
  have hr := e_239_2
  linear_combination hr

theorem publicBatchWrapper86_f4426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 15) = a (.wire 15 23) * a (.virt 2714) := by
  have c15672 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15673 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15674 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_239_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_3
  simp only [← c15672, ← c15673, ← c15674] at e_239_3
  have hr := e_239_3
  linear_combination hr

theorem publicBatchWrapper86_f4427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 19) = a (.wire 15 23) * a (.virt 2716) := by
  have c15675 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15676 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15677 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_239_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_4
  simp only [← c15675, ← c15676, ← c15677] at e_239_4
  have hr := e_239_4
  linear_combination hr

theorem publicBatchWrapper86_f4428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 23) = a (.wire 15 23) * a (.virt 2717) := by
  have c15678 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15679 := (publicBatchWrapper86_copies489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15680 := (publicBatchWrapper86_copies490 a h).1
  have e_239_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_5
  simp only [← c15678, ← c15679, ← c15680] at e_239_5
  have hr := e_239_5
  linear_combination hr

theorem publicBatchWrapper86_f4429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 27) = a (.wire 15 23) * a (.virt 2718) := by
  have c15681 := (publicBatchWrapper86_copies490 a h).2.1
  have c15682 := (publicBatchWrapper86_copies490 a h).2.2.1
  have c15683 := (publicBatchWrapper86_copies490 a h).2.2.2.1
  have e_239_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_6
  simp only [← c15681, ← c15682, ← c15683] at e_239_6
  have hr := e_239_6
  linear_combination hr

theorem publicBatchWrapper86_f4430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 31) = a (.wire 15 23) * a (.virt 2719) := by
  have c15684 := (publicBatchWrapper86_copies490 a h).2.2.2.2.1
  have c15685 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.1
  have c15686 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.1
  have e_239_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_7
  simp only [← c15684, ← c15685, ← c15686] at e_239_7
  have hr := e_239_7
  linear_combination hr

theorem publicBatchWrapper86_f4431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 35) = a (.wire 15 23) * a (.virt 2721) := by
  have c15687 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.1
  have c15688 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.1
  have c15689 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.1
  have e_239_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_8
  simp only [← c15687, ← c15688, ← c15689] at e_239_8
  have hr := e_239_8
  linear_combination hr

theorem publicBatchWrapper86_f4432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 39) = a (.wire 15 23) * a (.virt 2722) := by
  have c15690 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15691 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15692 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_239_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_9
  simp only [← c15690, ← c15691, ← c15692] at e_239_9
  have hr := e_239_9
  linear_combination hr

theorem publicBatchWrapper86_f4433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 43) = a (.wire 15 23) * a (.virt 2723) := by
  have c15693 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15694 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15695 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_239_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_10
  simp only [← c15693, ← c15694, ← c15695] at e_239_10
  have hr := e_239_10
  linear_combination hr

theorem publicBatchWrapper86_f4434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 47) = a (.wire 15 23) * a (.virt 2724) := by
  have c15696 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15697 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15698 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_239_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_11
  simp only [← c15696, ← c15697, ← c15698] at e_239_11
  have hr := e_239_11
  linear_combination hr

theorem publicBatchWrapper86_f4435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 51) = a (.wire 15 23) * a (.virt 2726) := by
  have c15699 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15700 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15701 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_239_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_12
  simp only [← c15699, ← c15700, ← c15701] at e_239_12
  have hr := e_239_12
  linear_combination hr

theorem publicBatchWrapper86_f4436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 55) = a (.wire 15 23) * a (.virt 2727) := by
  have c15702 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15703 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15704 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_239_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_13
  simp only [← c15702, ← c15703, ← c15704] at e_239_13
  have hr := e_239_13
  linear_combination hr

theorem publicBatchWrapper86_f4437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 59) = a (.wire 15 23) * a (.virt 2728) := by
  have c15705 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15706 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15707 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_239_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_14
  simp only [← c15705, ← c15706, ← c15707] at e_239_14
  have hr := e_239_14
  linear_combination hr

theorem publicBatchWrapper86_f4438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 63) = a (.wire 15 23) * a (.virt 2729) := by
  have c15708 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15709 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15710 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_239_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_15
  simp only [← c15708, ← c15709, ← c15710] at e_239_15
  have hr := e_239_15
  linear_combination hr

theorem publicBatchWrapper86_f4439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 67) = a (.wire 15 23) * a (.virt 2731) := by
  have c15711 := (publicBatchWrapper86_copies490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15712 := (publicBatchWrapper86_copies491 a h).1
  have c15713 := (publicBatchWrapper86_copies491 a h).2.1
  have e_239_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_16
  simp only [← c15711, ← c15712, ← c15713] at e_239_16
  have hr := e_239_16
  linear_combination hr

theorem publicBatchWrapper86_f4440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 71) = a (.wire 15 23) * a (.virt 2732) := by
  have c15714 := (publicBatchWrapper86_copies491 a h).2.2.1
  have c15715 := (publicBatchWrapper86_copies491 a h).2.2.2.1
  have c15716 := (publicBatchWrapper86_copies491 a h).2.2.2.2.1
  have e_239_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_17
  simp only [← c15714, ← c15715, ← c15716] at e_239_17
  have hr := e_239_17
  linear_combination hr

theorem publicBatchWrapper86_f4441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 75) = a (.wire 15 23) * a (.virt 2733) := by
  have c15717 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.1
  have c15718 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.1
  have c15719 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.1
  have e_239_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_18
  simp only [← c15717, ← c15718, ← c15719] at e_239_18
  have hr := e_239_18
  linear_combination hr

theorem publicBatchWrapper86_f4442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 239 79) = a (.wire 15 23) * a (.virt 2734) := by
  have c15720 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.1
  have c15721 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.1
  have c15722 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_239_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row239 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_239_19
  simp only [← c15720, ← c15721, ← c15722] at e_239_19
  have hr := e_239_19
  linear_combination hr

theorem publicBatchWrapper86_f4443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 3) = a (.wire 15 23) * a (.virt 2736) := by
  have c15723 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15724 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15725 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_240_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_0
  simp only [← c15723, ← c15724, ← c15725] at e_240_0
  have hr := e_240_0
  linear_combination hr

theorem publicBatchWrapper86_f4444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 7) = a (.wire 15 23) * a (.virt 2737) := by
  have c15726 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15727 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15728 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_240_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_1
  simp only [← c15726, ← c15727, ← c15728] at e_240_1
  have hr := e_240_1
  linear_combination hr

theorem publicBatchWrapper86_f4445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 11) = a (.wire 15 23) * a (.virt 2738) := by
  have c15729 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15730 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15731 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_240_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_2
  simp only [← c15729, ← c15730, ← c15731] at e_240_2
  have hr := e_240_2
  linear_combination hr

theorem publicBatchWrapper86_f4446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 15) = a (.wire 15 23) * a (.virt 2739) := by
  have c15732 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15733 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15734 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_240_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_3
  simp only [← c15732, ← c15733, ← c15734] at e_240_3
  have hr := e_240_3
  linear_combination hr

theorem publicBatchWrapper86_f4447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 19) = a (.wire 15 23) * a (.virt 2741) := by
  have c15735 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15736 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15737 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_240_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_4
  simp only [← c15735, ← c15736, ← c15737] at e_240_4
  have hr := e_240_4
  linear_combination hr

theorem publicBatchWrapper86_f4448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 23) = a (.wire 15 23) * a (.virt 2742) := by
  have c15738 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15739 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15740 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_240_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_5
  simp only [← c15738, ← c15739, ← c15740] at e_240_5
  have hr := e_240_5
  linear_combination hr

theorem publicBatchWrapper86_f4449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 27) = a (.wire 15 23) * a (.virt 2743) := by
  have c15741 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15742 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15743 := (publicBatchWrapper86_copies491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_240_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_6
  simp only [← c15741, ← c15742, ← c15743] at e_240_6
  have hr := e_240_6
  linear_combination hr

theorem publicBatchWrapper86_f4450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 31) = a (.wire 15 23) * a (.virt 2744) := by
  have c15744 := (publicBatchWrapper86_copies492 a h).1
  have c15745 := (publicBatchWrapper86_copies492 a h).2.1
  have c15746 := (publicBatchWrapper86_copies492 a h).2.2.1
  have e_240_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_7
  simp only [← c15744, ← c15745, ← c15746] at e_240_7
  have hr := e_240_7
  linear_combination hr

theorem publicBatchWrapper86_f4451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 35) = a (.wire 15 23) * a (.virt 2746) := by
  have c15747 := (publicBatchWrapper86_copies492 a h).2.2.2.1
  have c15748 := (publicBatchWrapper86_copies492 a h).2.2.2.2.1
  have c15749 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.1
  have e_240_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_8
  simp only [← c15747, ← c15748, ← c15749] at e_240_8
  have hr := e_240_8
  linear_combination hr

theorem publicBatchWrapper86_f4452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 39) = a (.wire 15 23) * a (.virt 2747) := by
  have c15750 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.1
  have c15751 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.1
  have c15752 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.1
  have e_240_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_9
  simp only [← c15750, ← c15751, ← c15752] at e_240_9
  have hr := e_240_9
  linear_combination hr

theorem publicBatchWrapper86_f4453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 43) = a (.wire 15 23) * a (.virt 2748) := by
  have c15753 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.1
  have c15754 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15755 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_240_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_10
  simp only [← c15753, ← c15754, ← c15755] at e_240_10
  have hr := e_240_10
  linear_combination hr

theorem publicBatchWrapper86_f4454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 47) = a (.wire 15 23) * a (.virt 2749) := by
  have c15756 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15757 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15758 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_240_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_11
  simp only [← c15756, ← c15757, ← c15758] at e_240_11
  have hr := e_240_11
  linear_combination hr

theorem publicBatchWrapper86_f4455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 51) = a (.wire 15 23) * a (.virt 2751) := by
  have c15759 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15760 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15761 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_240_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_12
  simp only [← c15759, ← c15760, ← c15761] at e_240_12
  have hr := e_240_12
  linear_combination hr

theorem publicBatchWrapper86_f4456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 55) = a (.wire 15 23) * a (.virt 2752) := by
  have c15762 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15763 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15764 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_240_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_13
  simp only [← c15762, ← c15763, ← c15764] at e_240_13
  have hr := e_240_13
  linear_combination hr

theorem publicBatchWrapper86_f4457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 59) = a (.wire 15 23) * a (.virt 2753) := by
  have c15765 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15766 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15767 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_240_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_14
  simp only [← c15765, ← c15766, ← c15767] at e_240_14
  have hr := e_240_14
  linear_combination hr

theorem publicBatchWrapper86_f4458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 63) = a (.wire 15 23) * a (.virt 2754) := by
  have c15768 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15769 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15770 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_240_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_15
  simp only [← c15768, ← c15769, ← c15770] at e_240_15
  have hr := e_240_15
  linear_combination hr

theorem publicBatchWrapper86_f4459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 67) = a (.wire 15 23) * a (.virt 2756) := by
  have c15771 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15772 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15773 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_240_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_16
  simp only [← c15771, ← c15772, ← c15773] at e_240_16
  have hr := e_240_16
  linear_combination hr

theorem publicBatchWrapper86_f4460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 71) = a (.wire 15 23) * a (.virt 2757) := by
  have c15774 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15775 := (publicBatchWrapper86_copies492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15776 := (publicBatchWrapper86_copies493 a h).1
  have e_240_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_17
  simp only [← c15774, ← c15775, ← c15776] at e_240_17
  have hr := e_240_17
  linear_combination hr

theorem publicBatchWrapper86_f4461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 75) = a (.wire 15 23) * a (.virt 2758) := by
  have c15777 := (publicBatchWrapper86_copies493 a h).2.1
  have c15778 := (publicBatchWrapper86_copies493 a h).2.2.1
  have c15779 := (publicBatchWrapper86_copies493 a h).2.2.2.1
  have e_240_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_18
  simp only [← c15777, ← c15778, ← c15779] at e_240_18
  have hr := e_240_18
  linear_combination hr

theorem publicBatchWrapper86_f4462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 240 79) = a (.wire 15 23) * a (.virt 2759) := by
  have c15780 := (publicBatchWrapper86_copies493 a h).2.2.2.2.1
  have c15781 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.1
  have c15782 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.1
  have e_240_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row240 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_240_19
  simp only [← c15780, ← c15781, ← c15782] at e_240_19
  have hr := e_240_19
  linear_combination hr

theorem publicBatchWrapper86_f4463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 3) = a (.wire 15 23) * a (.virt 2761) := by
  have c15783 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.1
  have c15784 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.1
  have c15785 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.1
  have e_241_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_0
  simp only [← c15783, ← c15784, ← c15785] at e_241_0
  have hr := e_241_0
  linear_combination hr

theorem publicBatchWrapper86_f4464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 7) = a (.wire 15 23) * a (.virt 2762) := by
  have c15786 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15787 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15788 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_241_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_1
  simp only [← c15786, ← c15787, ← c15788] at e_241_1
  have hr := e_241_1
  linear_combination hr

theorem publicBatchWrapper86_f4465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 11) = a (.wire 15 23) * a (.virt 2763) := by
  have c15789 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15790 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15791 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_241_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_2
  simp only [← c15789, ← c15790, ← c15791] at e_241_2
  have hr := e_241_2
  linear_combination hr

theorem publicBatchWrapper86_f4466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 15) = a (.wire 15 23) * a (.virt 2764) := by
  have c15792 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15793 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15794 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_241_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_3
  simp only [← c15792, ← c15793, ← c15794] at e_241_3
  have hr := e_241_3
  linear_combination hr

theorem publicBatchWrapper86_f4467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 19) = a (.wire 15 23) * a (.virt 2766) := by
  have c15795 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15796 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15797 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_241_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_4
  simp only [← c15795, ← c15796, ← c15797] at e_241_4
  have hr := e_241_4
  linear_combination hr

theorem publicBatchWrapper86_f4468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 23) = a (.wire 15 23) * a (.virt 2767) := by
  have c15798 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15799 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15800 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_241_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_5
  simp only [← c15798, ← c15799, ← c15800] at e_241_5
  have hr := e_241_5
  linear_combination hr

theorem publicBatchWrapper86_f4469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 27) = a (.wire 15 23) * a (.virt 2768) := by
  have c15801 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15802 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15803 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_241_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_6
  simp only [← c15801, ← c15802, ← c15803] at e_241_6
  have hr := e_241_6
  linear_combination hr

theorem publicBatchWrapper86_f4470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 31) = a (.wire 15 23) * a (.virt 2769) := by
  have c15804 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15805 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15806 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_241_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_7
  simp only [← c15804, ← c15805, ← c15806] at e_241_7
  have hr := e_241_7
  linear_combination hr

theorem publicBatchWrapper86_f4471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 35) = a (.wire 15 59) * a (.virt 2811) := by
  have c15807 := (publicBatchWrapper86_copies493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15808 := (publicBatchWrapper86_copies494 a h).1
  have c15809 := (publicBatchWrapper86_copies494 a h).2.1
  have e_241_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_8
  simp only [← c15807, ← c15808, ← c15809] at e_241_8
  have hr := e_241_8
  linear_combination hr

theorem publicBatchWrapper86_f4472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 39) = a (.wire 15 59) * a (.virt 2812) := by
  have c15810 := (publicBatchWrapper86_copies494 a h).2.2.1
  have c15811 := (publicBatchWrapper86_copies494 a h).2.2.2.1
  have c15812 := (publicBatchWrapper86_copies494 a h).2.2.2.2.1
  have e_241_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_9
  simp only [← c15810, ← c15811, ← c15812] at e_241_9
  have hr := e_241_9
  linear_combination hr

theorem publicBatchWrapper86_f4473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 43) = a (.wire 15 59) * a (.virt 2813) := by
  have c15813 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.1
  have c15814 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.1
  have c15815 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.1
  have e_241_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_10
  simp only [← c15813, ← c15814, ← c15815] at e_241_10
  have hr := e_241_10
  linear_combination hr

theorem publicBatchWrapper86_f4474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 47) = a (.wire 15 59) * a (.virt 2814) := by
  have c15816 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.1
  have c15817 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.1
  have c15818 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_241_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_11
  simp only [← c15816, ← c15817, ← c15818] at e_241_11
  have hr := e_241_11
  linear_combination hr

theorem publicBatchWrapper86_f4475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 51) = a (.wire 15 59) * a (.virt 2816) := by
  have c15819 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15820 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15821 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_241_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_12
  simp only [← c15819, ← c15820, ← c15821] at e_241_12
  have hr := e_241_12
  linear_combination hr

theorem publicBatchWrapper86_f4476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 55) = a (.wire 15 59) * a (.virt 2817) := by
  have c15822 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15823 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15824 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_241_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_13
  simp only [← c15822, ← c15823, ← c15824] at e_241_13
  have hr := e_241_13
  linear_combination hr

theorem publicBatchWrapper86_f4477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 59) = a (.wire 15 59) * a (.virt 2818) := by
  have c15825 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15826 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15827 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_241_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_14
  simp only [← c15825, ← c15826, ← c15827] at e_241_14
  have hr := e_241_14
  linear_combination hr

theorem publicBatchWrapper86_f4478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 63) = a (.wire 15 59) * a (.virt 2819) := by
  have c15828 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15829 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15830 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_241_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_15
  simp only [← c15828, ← c15829, ← c15830] at e_241_15
  have hr := e_241_15
  linear_combination hr

theorem publicBatchWrapper86_f4479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 67) = a (.wire 15 59) * a (.virt 2821) := by
  have c15831 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15832 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15833 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_241_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_16
  simp only [← c15831, ← c15832, ← c15833] at e_241_16
  have hr := e_241_16
  linear_combination hr

theorem publicBatchWrapper86_f4480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 71) = a (.wire 15 59) * a (.virt 2822) := by
  have c15834 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15835 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15836 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_241_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_17
  simp only [← c15834, ← c15835, ← c15836] at e_241_17
  have hr := e_241_17
  linear_combination hr

theorem publicBatchWrapper86_f4481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 75) = a (.wire 15 59) * a (.virt 2823) := by
  have c15837 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15838 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15839 := (publicBatchWrapper86_copies494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_241_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_18
  simp only [← c15837, ← c15838, ← c15839] at e_241_18
  have hr := e_241_18
  linear_combination hr

theorem publicBatchWrapper86_f4482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 241 79) = a (.wire 15 59) * a (.virt 2824) := by
  have c15840 := (publicBatchWrapper86_copies495 a h).1
  have c15841 := (publicBatchWrapper86_copies495 a h).2.1
  have c15842 := (publicBatchWrapper86_copies495 a h).2.2.1
  have e_241_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row241 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_241_19
  simp only [← c15840, ← c15841, ← c15842] at e_241_19
  have hr := e_241_19
  linear_combination hr

theorem publicBatchWrapper86_f4483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 3) = a (.wire 15 59) * a (.virt 2826) := by
  have c15843 := (publicBatchWrapper86_copies495 a h).2.2.2.1
  have c15844 := (publicBatchWrapper86_copies495 a h).2.2.2.2.1
  have c15845 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.1
  have e_242_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_0
  simp only [← c15843, ← c15844, ← c15845] at e_242_0
  have hr := e_242_0
  linear_combination hr

theorem publicBatchWrapper86_f4484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 7) = a (.wire 15 59) * a (.virt 2827) := by
  have c15846 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.1
  have c15847 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.1
  have c15848 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.1
  have e_242_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_1
  simp only [← c15846, ← c15847, ← c15848] at e_242_1
  have hr := e_242_1
  linear_combination hr

theorem publicBatchWrapper86_f4485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 11) = a (.wire 15 59) * a (.virt 2828) := by
  have c15849 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.1
  have c15850 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15851 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_242_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_2
  simp only [← c15849, ← c15850, ← c15851] at e_242_2
  have hr := e_242_2
  linear_combination hr

theorem publicBatchWrapper86_f4486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 15) = a (.wire 15 59) * a (.virt 2829) := by
  have c15852 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15853 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15854 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_242_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_3
  simp only [← c15852, ← c15853, ← c15854] at e_242_3
  have hr := e_242_3
  linear_combination hr

theorem publicBatchWrapper86_f4487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 19) = a (.wire 15 59) * a (.virt 2831) := by
  have c15855 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15856 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15857 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_242_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_4
  simp only [← c15855, ← c15856, ← c15857] at e_242_4
  have hr := e_242_4
  linear_combination hr

theorem publicBatchWrapper86_f4488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 23) = a (.wire 15 59) * a (.virt 2832) := by
  have c15858 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15859 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15860 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_242_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_5
  simp only [← c15858, ← c15859, ← c15860] at e_242_5
  have hr := e_242_5
  linear_combination hr

theorem publicBatchWrapper86_f4489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 27) = a (.wire 15 59) * a (.virt 2833) := by
  have c15861 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15862 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15863 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_242_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_6
  simp only [← c15861, ← c15862, ← c15863] at e_242_6
  have hr := e_242_6
  linear_combination hr

theorem publicBatchWrapper86_f4490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 31) = a (.wire 15 59) * a (.virt 2834) := by
  have c15864 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15865 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15866 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_242_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_7
  simp only [← c15864, ← c15865, ← c15866] at e_242_7
  have hr := e_242_7
  linear_combination hr

theorem publicBatchWrapper86_f4491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 35) = a (.wire 15 59) * a (.virt 2836) := by
  have c15867 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15868 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15869 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_242_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_8
  simp only [← c15867, ← c15868, ← c15869] at e_242_8
  have hr := e_242_8
  linear_combination hr

theorem publicBatchWrapper86_f4492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 39) = a (.wire 15 59) * a (.virt 2837) := by
  have c15870 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15871 := (publicBatchWrapper86_copies495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15872 := (publicBatchWrapper86_copies496 a h).1
  have e_242_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_9
  simp only [← c15870, ← c15871, ← c15872] at e_242_9
  have hr := e_242_9
  linear_combination hr

theorem publicBatchWrapper86_f4493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 43) = a (.wire 15 59) * a (.virt 2838) := by
  have c15873 := (publicBatchWrapper86_copies496 a h).2.1
  have c15874 := (publicBatchWrapper86_copies496 a h).2.2.1
  have c15875 := (publicBatchWrapper86_copies496 a h).2.2.2.1
  have e_242_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_10
  simp only [← c15873, ← c15874, ← c15875] at e_242_10
  have hr := e_242_10
  linear_combination hr

theorem publicBatchWrapper86_f4494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 47) = a (.wire 15 59) * a (.virt 2839) := by
  have c15876 := (publicBatchWrapper86_copies496 a h).2.2.2.2.1
  have c15877 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.1
  have c15878 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.1
  have e_242_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_11
  simp only [← c15876, ← c15877, ← c15878] at e_242_11
  have hr := e_242_11
  linear_combination hr

theorem publicBatchWrapper86_f4495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 51) = a (.wire 15 59) * a (.virt 2841) := by
  have c15879 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.1
  have c15880 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.1
  have c15881 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.1
  have e_242_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_12
  simp only [← c15879, ← c15880, ← c15881] at e_242_12
  have hr := e_242_12
  linear_combination hr

theorem publicBatchWrapper86_f4496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 55) = a (.wire 15 59) * a (.virt 2842) := by
  have c15882 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15883 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15884 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_242_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_13
  simp only [← c15882, ← c15883, ← c15884] at e_242_13
  have hr := e_242_13
  linear_combination hr

theorem publicBatchWrapper86_f4497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 59) = a (.wire 15 59) * a (.virt 2843) := by
  have c15885 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15886 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15887 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_242_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_14
  simp only [← c15885, ← c15886, ← c15887] at e_242_14
  have hr := e_242_14
  linear_combination hr

theorem publicBatchWrapper86_f4498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 63) = a (.wire 15 59) * a (.virt 2844) := by
  have c15888 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15889 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15890 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_242_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_15
  simp only [← c15888, ← c15889, ← c15890] at e_242_15
  have hr := e_242_15
  linear_combination hr

theorem publicBatchWrapper86_f4499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 67) = a (.wire 15 59) * a (.virt 2846) := by
  have c15891 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15892 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15893 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_242_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_16
  simp only [← c15891, ← c15892, ← c15893] at e_242_16
  have hr := e_242_16
  linear_combination hr

theorem publicBatchWrapper86_f4500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 71) = a (.wire 15 59) * a (.virt 2847) := by
  have c15894 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15895 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15896 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_242_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_17
  simp only [← c15894, ← c15895, ← c15896] at e_242_17
  have hr := e_242_17
  linear_combination hr

theorem publicBatchWrapper86_f4501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 75) = a (.wire 15 59) * a (.virt 2848) := by
  have c15897 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15898 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15899 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_242_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_18
  simp only [← c15897, ← c15898, ← c15899] at e_242_18
  have hr := e_242_18
  linear_combination hr

theorem publicBatchWrapper86_f4502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 242 79) = a (.wire 15 59) * a (.virt 2849) := by
  have c15900 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15901 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15902 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_242_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row242 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_242_19
  simp only [← c15900, ← c15901, ← c15902] at e_242_19
  have hr := e_242_19
  linear_combination hr

theorem publicBatchWrapper86_f4503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 3) = a (.wire 15 59) * a (.virt 2851) := by
  have c15903 := (publicBatchWrapper86_copies496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15904 := (publicBatchWrapper86_copies497 a h).1
  have c15905 := (publicBatchWrapper86_copies497 a h).2.1
  have e_243_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_0
  simp only [← c15903, ← c15904, ← c15905] at e_243_0
  have hr := e_243_0
  linear_combination hr

theorem publicBatchWrapper86_f4504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 7) = a (.wire 15 59) * a (.virt 2852) := by
  have c15906 := (publicBatchWrapper86_copies497 a h).2.2.1
  have c15907 := (publicBatchWrapper86_copies497 a h).2.2.2.1
  have c15908 := (publicBatchWrapper86_copies497 a h).2.2.2.2.1
  have e_243_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_1
  simp only [← c15906, ← c15907, ← c15908] at e_243_1
  have hr := e_243_1
  linear_combination hr

theorem publicBatchWrapper86_f4505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 11) = a (.wire 15 59) * a (.virt 2853) := by
  have c15909 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.1
  have c15910 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.1
  have c15911 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.1
  have e_243_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_2
  simp only [← c15909, ← c15910, ← c15911] at e_243_2
  have hr := e_243_2
  linear_combination hr

theorem publicBatchWrapper86_f4506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 15) = a (.wire 15 59) * a (.virt 2854) := by
  have c15912 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.1
  have c15913 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.1
  have c15914 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_243_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_3
  simp only [← c15912, ← c15913, ← c15914] at e_243_3
  have hr := e_243_3
  linear_combination hr

theorem publicBatchWrapper86_f4507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 19) = a (.wire 15 59) * a (.virt 2856) := by
  have c15915 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15916 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15917 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_243_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_4
  simp only [← c15915, ← c15916, ← c15917] at e_243_4
  have hr := e_243_4
  linear_combination hr

theorem publicBatchWrapper86_f4508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 23) = a (.wire 15 59) * a (.virt 2857) := by
  have c15918 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15919 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15920 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_243_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_5
  simp only [← c15918, ← c15919, ← c15920] at e_243_5
  have hr := e_243_5
  linear_combination hr

theorem publicBatchWrapper86_f4509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 27) = a (.wire 15 59) * a (.virt 2858) := by
  have c15921 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15922 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15923 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_243_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_6
  simp only [← c15921, ← c15922, ← c15923] at e_243_6
  have hr := e_243_6
  linear_combination hr

theorem publicBatchWrapper86_f4510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 31) = a (.wire 15 59) * a (.virt 2859) := by
  have c15924 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15925 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15926 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_243_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_7
  simp only [← c15924, ← c15925, ← c15926] at e_243_7
  have hr := e_243_7
  linear_combination hr

theorem publicBatchWrapper86_f4511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 35) = a (.wire 15 59) * a (.virt 2861) := by
  have c15927 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15928 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15929 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_243_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_8
  simp only [← c15927, ← c15928, ← c15929] at e_243_8
  have hr := e_243_8
  linear_combination hr

theorem publicBatchWrapper86_f4512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 39) = a (.wire 15 59) * a (.virt 2862) := by
  have c15930 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15931 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15932 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_243_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_9
  simp only [← c15930, ← c15931, ← c15932] at e_243_9
  have hr := e_243_9
  linear_combination hr

theorem publicBatchWrapper86_f4513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 43) = a (.wire 15 59) * a (.virt 2863) := by
  have c15933 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15934 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15935 := (publicBatchWrapper86_copies497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_243_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_10
  simp only [← c15933, ← c15934, ← c15935] at e_243_10
  have hr := e_243_10
  linear_combination hr

theorem publicBatchWrapper86_f4514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 47) = a (.wire 15 59) * a (.virt 2864) := by
  have c15936 := (publicBatchWrapper86_copies498 a h).1
  have c15937 := (publicBatchWrapper86_copies498 a h).2.1
  have c15938 := (publicBatchWrapper86_copies498 a h).2.2.1
  have e_243_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_11
  simp only [← c15936, ← c15937, ← c15938] at e_243_11
  have hr := e_243_11
  linear_combination hr

theorem publicBatchWrapper86_f4515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 51) = a (.wire 15 59) * a (.virt 2866) := by
  have c15939 := (publicBatchWrapper86_copies498 a h).2.2.2.1
  have c15940 := (publicBatchWrapper86_copies498 a h).2.2.2.2.1
  have c15941 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.1
  have e_243_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_12
  simp only [← c15939, ← c15940, ← c15941] at e_243_12
  have hr := e_243_12
  linear_combination hr

theorem publicBatchWrapper86_f4516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 55) = a (.wire 15 59) * a (.virt 2867) := by
  have c15942 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.1
  have c15943 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.1
  have c15944 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.1
  have e_243_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_13
  simp only [← c15942, ← c15943, ← c15944] at e_243_13
  have hr := e_243_13
  linear_combination hr

theorem publicBatchWrapper86_f4517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 59) = a (.wire 15 59) * a (.virt 2868) := by
  have c15945 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.1
  have c15946 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15947 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_243_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_14
  simp only [← c15945, ← c15946, ← c15947] at e_243_14
  have hr := e_243_14
  linear_combination hr

theorem publicBatchWrapper86_f4518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 63) = a (.wire 15 59) * a (.virt 2869) := by
  have c15948 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15949 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15950 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_243_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_15
  simp only [← c15948, ← c15949, ← c15950] at e_243_15
  have hr := e_243_15
  linear_combination hr

theorem publicBatchWrapper86_f4519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 67) = a (.wire 15 59) * a (.virt 2871) := by
  have c15951 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15952 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15953 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_243_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_16
  simp only [← c15951, ← c15952, ← c15953] at e_243_16
  have hr := e_243_16
  linear_combination hr

theorem publicBatchWrapper86_f4520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 71) = a (.wire 15 59) * a (.virt 2872) := by
  have c15954 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15955 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15956 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_243_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_17
  simp only [← c15954, ← c15955, ← c15956] at e_243_17
  have hr := e_243_17
  linear_combination hr

theorem publicBatchWrapper86_f4521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 75) = a (.wire 15 59) * a (.virt 2873) := by
  have c15957 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15958 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15959 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_243_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_18
  simp only [← c15957, ← c15958, ← c15959] at e_243_18
  have hr := e_243_18
  linear_combination hr

theorem publicBatchWrapper86_f4522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 243 79) = a (.wire 15 59) * a (.virt 2874) := by
  have c15960 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15961 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15962 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_243_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row243 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_243_19
  simp only [← c15960, ← c15961, ← c15962] at e_243_19
  have hr := e_243_19
  linear_combination hr

theorem publicBatchWrapper86_f4523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 3) = a (.wire 15 59) * a (.virt 2876) := by
  have c15963 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15964 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15965 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_244_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_0
  simp only [← c15963, ← c15964, ← c15965] at e_244_0
  have hr := e_244_0
  linear_combination hr

theorem publicBatchWrapper86_f4524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 7) = a (.wire 15 59) * a (.virt 2877) := by
  have c15966 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15967 := (publicBatchWrapper86_copies498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c15968 := (publicBatchWrapper86_copies499 a h).1
  have e_244_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_1
  simp only [← c15966, ← c15967, ← c15968] at e_244_1
  have hr := e_244_1
  linear_combination hr

theorem publicBatchWrapper86_f4525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 11) = a (.wire 15 59) * a (.virt 2878) := by
  have c15969 := (publicBatchWrapper86_copies499 a h).2.1
  have c15970 := (publicBatchWrapper86_copies499 a h).2.2.1
  have c15971 := (publicBatchWrapper86_copies499 a h).2.2.2.1
  have e_244_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_2
  simp only [← c15969, ← c15970, ← c15971] at e_244_2
  have hr := e_244_2
  linear_combination hr

theorem publicBatchWrapper86_f4526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 15) = a (.wire 15 59) * a (.virt 2879) := by
  have c15972 := (publicBatchWrapper86_copies499 a h).2.2.2.2.1
  have c15973 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.1
  have c15974 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.1
  have e_244_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_3
  simp only [← c15972, ← c15973, ← c15974] at e_244_3
  have hr := e_244_3
  linear_combination hr

theorem publicBatchWrapper86_f4527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 19) = a (.wire 15 59) * a (.virt 2881) := by
  have c15975 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.1
  have c15976 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.1
  have c15977 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.1
  have e_244_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_4
  simp only [← c15975, ← c15976, ← c15977] at e_244_4
  have hr := e_244_4
  linear_combination hr

theorem publicBatchWrapper86_f4528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 23) = a (.wire 15 59) * a (.virt 2882) := by
  have c15978 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.1
  have c15979 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c15980 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_244_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_5
  simp only [← c15978, ← c15979, ← c15980] at e_244_5
  have hr := e_244_5
  linear_combination hr

theorem publicBatchWrapper86_f4529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 27) = a (.wire 15 59) * a (.virt 2883) := by
  have c15981 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15982 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15983 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_244_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_6
  simp only [← c15981, ← c15982, ← c15983] at e_244_6
  have hr := e_244_6
  linear_combination hr

theorem publicBatchWrapper86_f4530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 31) = a (.wire 15 59) * a (.virt 2884) := by
  have c15984 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15985 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15986 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_244_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_7
  simp only [← c15984, ← c15985, ← c15986] at e_244_7
  have hr := e_244_7
  linear_combination hr

theorem publicBatchWrapper86_f4531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 35) = a (.wire 15 59) * a (.virt 2886) := by
  have c15987 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15988 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15989 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_244_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_8
  simp only [← c15987, ← c15988, ← c15989] at e_244_8
  have hr := e_244_8
  linear_combination hr

theorem publicBatchWrapper86_f4532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 39) = a (.wire 15 59) * a (.virt 2887) := by
  have c15990 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15991 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15992 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_244_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_9
  simp only [← c15990, ← c15991, ← c15992] at e_244_9
  have hr := e_244_9
  linear_combination hr

theorem publicBatchWrapper86_f4533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 43) = a (.wire 15 59) * a (.virt 2888) := by
  have c15993 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15994 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15995 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_244_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_10
  simp only [← c15993, ← c15994, ← c15995] at e_244_10
  have hr := e_244_10
  linear_combination hr

theorem publicBatchWrapper86_f4534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 47) = a (.wire 15 59) * a (.virt 2889) := by
  have c15996 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15997 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15998 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_244_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_11
  simp only [← c15996, ← c15997, ← c15998] at e_244_11
  have hr := e_244_11
  linear_combination hr

theorem publicBatchWrapper86_f4535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 51) = a (.wire 15 59) * a (.virt 2891) := by
  have c15999 := (publicBatchWrapper86_copies499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16000 := (publicBatchWrapper86_copies500 a h).1
  have c16001 := (publicBatchWrapper86_copies500 a h).2.1
  have e_244_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_12
  simp only [← c15999, ← c16000, ← c16001] at e_244_12
  have hr := e_244_12
  linear_combination hr

theorem publicBatchWrapper86_f4536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 55) = a (.wire 15 59) * a (.virt 2892) := by
  have c16002 := (publicBatchWrapper86_copies500 a h).2.2.1
  have c16003 := (publicBatchWrapper86_copies500 a h).2.2.2.1
  have c16004 := (publicBatchWrapper86_copies500 a h).2.2.2.2.1
  have e_244_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_13
  simp only [← c16002, ← c16003, ← c16004] at e_244_13
  have hr := e_244_13
  linear_combination hr

theorem publicBatchWrapper86_f4537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 59) = a (.wire 15 59) * a (.virt 2893) := by
  have c16005 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.1
  have c16006 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.1
  have c16007 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.1
  have e_244_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_14
  simp only [← c16005, ← c16006, ← c16007] at e_244_14
  have hr := e_244_14
  linear_combination hr

theorem publicBatchWrapper86_f4538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 63) = a (.wire 15 59) * a (.virt 2894) := by
  have c16008 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.1
  have c16009 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.1
  have c16010 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_244_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_15
  simp only [← c16008, ← c16009, ← c16010] at e_244_15
  have hr := e_244_15
  linear_combination hr

theorem publicBatchWrapper86_f4539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 67) = a (.wire 15 59) * a (.virt 2896) := by
  have c16011 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16012 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16013 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_244_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_16
  simp only [← c16011, ← c16012, ← c16013] at e_244_16
  have hr := e_244_16
  linear_combination hr

theorem publicBatchWrapper86_f4540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 71) = a (.wire 15 59) * a (.virt 2897) := by
  have c16014 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16015 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16016 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_244_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_17
  simp only [← c16014, ← c16015, ← c16016] at e_244_17
  have hr := e_244_17
  linear_combination hr

theorem publicBatchWrapper86_f4541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 75) = a (.wire 15 59) * a (.virt 2898) := by
  have c16017 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16018 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16019 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_244_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_18
  simp only [← c16017, ← c16018, ← c16019] at e_244_18
  have hr := e_244_18
  linear_combination hr

theorem publicBatchWrapper86_f4542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 244 79) = a (.wire 15 59) * a (.virt 2899) := by
  have c16020 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16021 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16022 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_244_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row244 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_244_19
  simp only [← c16020, ← c16021, ← c16022] at e_244_19
  have hr := e_244_19
  linear_combination hr

theorem publicBatchWrapper86_f4543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 3) = a (.wire 15 59) * a (.virt 2901) := by
  have c16023 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16024 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16025 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_245_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_0
  simp only [← c16023, ← c16024, ← c16025] at e_245_0
  have hr := e_245_0
  linear_combination hr

theorem publicBatchWrapper86_f4544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 7) = a (.wire 15 59) * a (.virt 2902) := by
  have c16026 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16027 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16028 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_245_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_1
  simp only [← c16026, ← c16027, ← c16028] at e_245_1
  have hr := e_245_1
  linear_combination hr

theorem publicBatchWrapper86_f4545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 11) = a (.wire 15 59) * a (.virt 2903) := by
  have c16029 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16030 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16031 := (publicBatchWrapper86_copies500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_245_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_2
  simp only [← c16029, ← c16030, ← c16031] at e_245_2
  have hr := e_245_2
  linear_combination hr

theorem publicBatchWrapper86_f4546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 15) = a (.wire 15 59) * a (.virt 2904) := by
  have c16032 := (publicBatchWrapper86_copies501 a h).1
  have c16033 := (publicBatchWrapper86_copies501 a h).2.1
  have c16034 := (publicBatchWrapper86_copies501 a h).2.2.1
  have e_245_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_3
  simp only [← c16032, ← c16033, ← c16034] at e_245_3
  have hr := e_245_3
  linear_combination hr

theorem publicBatchWrapper86_f4547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 19) = a (.wire 15 59) * a (.virt 2906) := by
  have c16035 := (publicBatchWrapper86_copies501 a h).2.2.2.1
  have c16036 := (publicBatchWrapper86_copies501 a h).2.2.2.2.1
  have c16037 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.1
  have e_245_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_4
  simp only [← c16035, ← c16036, ← c16037] at e_245_4
  have hr := e_245_4
  linear_combination hr

theorem publicBatchWrapper86_f4548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 23) = a (.wire 15 59) * a (.virt 2907) := by
  have c16038 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.1
  have c16039 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.1
  have c16040 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.1
  have e_245_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_5
  simp only [← c16038, ← c16039, ← c16040] at e_245_5
  have hr := e_245_5
  linear_combination hr

theorem publicBatchWrapper86_f4549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 27) = a (.wire 15 59) * a (.virt 2908) := by
  have c16041 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.1
  have c16042 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16043 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_245_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_6
  simp only [← c16041, ← c16042, ← c16043] at e_245_6
  have hr := e_245_6
  linear_combination hr

theorem publicBatchWrapper86_f4550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 31) = a (.wire 15 59) * a (.virt 2909) := by
  have c16044 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16045 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16046 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_245_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_7
  simp only [← c16044, ← c16045, ← c16046] at e_245_7
  have hr := e_245_7
  linear_combination hr

theorem publicBatchWrapper86_f4551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 35) = a (.wire 15 59) * a (.virt 2911) := by
  have c16047 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16048 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16049 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_245_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_8
  simp only [← c16047, ← c16048, ← c16049] at e_245_8
  have hr := e_245_8
  linear_combination hr

theorem publicBatchWrapper86_f4552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 39) = a (.wire 15 59) * a (.virt 2912) := by
  have c16050 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16051 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16052 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_245_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_9
  simp only [← c16050, ← c16051, ← c16052] at e_245_9
  have hr := e_245_9
  linear_combination hr

theorem publicBatchWrapper86_f4553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 43) = a (.wire 15 59) * a (.virt 2913) := by
  have c16053 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16054 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16055 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_245_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_10
  simp only [← c16053, ← c16054, ← c16055] at e_245_10
  have hr := e_245_10
  linear_combination hr

theorem publicBatchWrapper86_f4554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 47) = a (.wire 15 59) * a (.virt 2914) := by
  have c16056 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16057 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16058 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_245_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_11
  simp only [← c16056, ← c16057, ← c16058] at e_245_11
  have hr := e_245_11
  linear_combination hr

theorem publicBatchWrapper86_f4555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 51) = a (.wire 15 59) * a (.virt 2916) := by
  have c16059 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16060 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16061 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_245_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_12
  simp only [← c16059, ← c16060, ← c16061] at e_245_12
  have hr := e_245_12
  linear_combination hr

theorem publicBatchWrapper86_f4556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 55) = a (.wire 15 59) * a (.virt 2917) := by
  have c16062 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16063 := (publicBatchWrapper86_copies501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16064 := (publicBatchWrapper86_copies502 a h).1
  have e_245_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_13
  simp only [← c16062, ← c16063, ← c16064] at e_245_13
  have hr := e_245_13
  linear_combination hr

theorem publicBatchWrapper86_f4557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 59) = a (.wire 15 59) * a (.virt 2918) := by
  have c16065 := (publicBatchWrapper86_copies502 a h).2.1
  have c16066 := (publicBatchWrapper86_copies502 a h).2.2.1
  have c16067 := (publicBatchWrapper86_copies502 a h).2.2.2.1
  have e_245_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_14
  simp only [← c16065, ← c16066, ← c16067] at e_245_14
  have hr := e_245_14
  linear_combination hr

theorem publicBatchWrapper86_f4558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 63) = a (.wire 15 59) * a (.virt 2919) := by
  have c16068 := (publicBatchWrapper86_copies502 a h).2.2.2.2.1
  have c16069 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.1
  have c16070 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.1
  have e_245_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_15
  simp only [← c16068, ← c16069, ← c16070] at e_245_15
  have hr := e_245_15
  linear_combination hr

theorem publicBatchWrapper86_f4559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 67) = a (.wire 15 59) * a (.virt 2921) := by
  have c16071 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.1
  have c16072 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.1
  have c16073 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.1
  have e_245_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_16
  simp only [← c16071, ← c16072, ← c16073] at e_245_16
  have hr := e_245_16
  linear_combination hr

theorem publicBatchWrapper86_f4560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 71) = a (.wire 15 59) * a (.virt 2922) := by
  have c16074 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16075 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16076 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_245_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_17
  simp only [← c16074, ← c16075, ← c16076] at e_245_17
  have hr := e_245_17
  linear_combination hr

theorem publicBatchWrapper86_f4561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 75) = a (.wire 15 59) * a (.virt 2923) := by
  have c16077 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16078 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16079 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_245_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_18
  simp only [← c16077, ← c16078, ← c16079] at e_245_18
  have hr := e_245_18
  linear_combination hr

theorem publicBatchWrapper86_f4562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 245 79) = a (.wire 15 59) * a (.virt 2924) := by
  have c16080 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16081 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16082 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_245_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row245 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_245_19
  simp only [← c16080, ← c16081, ← c16082] at e_245_19
  have hr := e_245_19
  linear_combination hr

theorem publicBatchWrapper86_f4563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 3) = a (.wire 15 59) * a (.virt 2926) := by
  have c16083 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16084 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16085 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_246_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_0
  simp only [← c16083, ← c16084, ← c16085] at e_246_0
  have hr := e_246_0
  linear_combination hr

theorem publicBatchWrapper86_f4564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 7) = a (.wire 15 59) * a (.virt 2927) := by
  have c16086 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16087 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16088 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_246_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_1
  simp only [← c16086, ← c16087, ← c16088] at e_246_1
  have hr := e_246_1
  linear_combination hr

theorem publicBatchWrapper86_f4565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 11) = a (.wire 15 59) * a (.virt 2928) := by
  have c16089 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16090 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16091 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_246_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_2
  simp only [← c16089, ← c16090, ← c16091] at e_246_2
  have hr := e_246_2
  linear_combination hr

theorem publicBatchWrapper86_f4566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 15) = a (.wire 15 59) * a (.virt 2929) := by
  have c16092 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16093 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16094 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_246_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_3
  simp only [← c16092, ← c16093, ← c16094] at e_246_3
  have hr := e_246_3
  linear_combination hr

theorem publicBatchWrapper86_f4567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 19) = a (.wire 15 59) * a (.virt 2931) := by
  have c16095 := (publicBatchWrapper86_copies502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16096 := (publicBatchWrapper86_copies503 a h).1
  have c16097 := (publicBatchWrapper86_copies503 a h).2.1
  have e_246_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_4
  simp only [← c16095, ← c16096, ← c16097] at e_246_4
  have hr := e_246_4
  linear_combination hr

theorem publicBatchWrapper86_f4568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 23) = a (.wire 15 59) * a (.virt 2932) := by
  have c16098 := (publicBatchWrapper86_copies503 a h).2.2.1
  have c16099 := (publicBatchWrapper86_copies503 a h).2.2.2.1
  have c16100 := (publicBatchWrapper86_copies503 a h).2.2.2.2.1
  have e_246_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_5
  simp only [← c16098, ← c16099, ← c16100] at e_246_5
  have hr := e_246_5
  linear_combination hr

theorem publicBatchWrapper86_f4569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 27) = a (.wire 15 59) * a (.virt 2933) := by
  have c16101 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.1
  have c16102 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.1
  have c16103 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.1
  have e_246_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_6
  simp only [← c16101, ← c16102, ← c16103] at e_246_6
  have hr := e_246_6
  linear_combination hr

theorem publicBatchWrapper86_f4570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 31) = a (.wire 15 59) * a (.virt 2934) := by
  have c16104 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.1
  have c16105 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.1
  have c16106 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_246_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_7
  simp only [← c16104, ← c16105, ← c16106] at e_246_7
  have hr := e_246_7
  linear_combination hr

theorem publicBatchWrapper86_f4571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 35) = a (.wire 15 59) * a (.virt 2936) := by
  have c16107 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16108 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16109 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_246_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_8
  simp only [← c16107, ← c16108, ← c16109] at e_246_8
  have hr := e_246_8
  linear_combination hr

theorem publicBatchWrapper86_f4572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 39) = a (.wire 15 59) * a (.virt 2937) := by
  have c16110 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16111 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16112 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_246_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_9
  simp only [← c16110, ← c16111, ← c16112] at e_246_9
  have hr := e_246_9
  linear_combination hr

theorem publicBatchWrapper86_f4573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 43) = a (.wire 15 59) * a (.virt 2938) := by
  have c16113 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16114 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16115 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_246_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_10
  simp only [← c16113, ← c16114, ← c16115] at e_246_10
  have hr := e_246_10
  linear_combination hr

theorem publicBatchWrapper86_f4574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 47) = a (.wire 15 59) * a (.virt 2939) := by
  have c16116 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16117 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16118 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_246_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_11
  simp only [← c16116, ← c16117, ← c16118] at e_246_11
  have hr := e_246_11
  linear_combination hr

theorem publicBatchWrapper86_f4575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 51) = a (.wire 15 59) * a (.virt 2941) := by
  have c16119 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16120 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16121 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_246_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_12
  simp only [← c16119, ← c16120, ← c16121] at e_246_12
  have hr := e_246_12
  linear_combination hr

theorem publicBatchWrapper86_f4576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 55) = a (.wire 15 59) * a (.virt 2942) := by
  have c16122 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16123 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16124 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_246_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_13
  simp only [← c16122, ← c16123, ← c16124] at e_246_13
  have hr := e_246_13
  linear_combination hr

theorem publicBatchWrapper86_f4577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 59) = a (.wire 15 59) * a (.virt 2943) := by
  have c16125 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16126 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16127 := (publicBatchWrapper86_copies503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_246_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_14
  simp only [← c16125, ← c16126, ← c16127] at e_246_14
  have hr := e_246_14
  linear_combination hr

theorem publicBatchWrapper86_f4578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 63) = a (.wire 15 59) * a (.virt 2944) := by
  have c16128 := (publicBatchWrapper86_copies504 a h).1
  have c16129 := (publicBatchWrapper86_copies504 a h).2.1
  have c16130 := (publicBatchWrapper86_copies504 a h).2.2.1
  have e_246_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_15
  simp only [← c16128, ← c16129, ← c16130] at e_246_15
  have hr := e_246_15
  linear_combination hr

theorem publicBatchWrapper86_f4579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 67) = a (.wire 15 59) * a (.virt 2946) := by
  have c16131 := (publicBatchWrapper86_copies504 a h).2.2.2.1
  have c16132 := (publicBatchWrapper86_copies504 a h).2.2.2.2.1
  have c16133 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.1
  have e_246_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_16
  simp only [← c16131, ← c16132, ← c16133] at e_246_16
  have hr := e_246_16
  linear_combination hr

theorem publicBatchWrapper86_f4580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 71) = a (.wire 15 59) * a (.virt 2947) := by
  have c16134 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.1
  have c16135 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.1
  have c16136 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.1
  have e_246_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_17
  simp only [← c16134, ← c16135, ← c16136] at e_246_17
  have hr := e_246_17
  linear_combination hr

theorem publicBatchWrapper86_f4581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 75) = a (.wire 15 59) * a (.virt 2948) := by
  have c16137 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.1
  have c16138 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16139 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_246_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_18
  simp only [← c16137, ← c16138, ← c16139] at e_246_18
  have hr := e_246_18
  linear_combination hr

theorem publicBatchWrapper86_f4582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 246 79) = a (.wire 15 59) * a (.virt 2949) := by
  have c16140 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16141 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16142 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_246_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row246 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_246_19
  simp only [← c16140, ← c16141, ← c16142] at e_246_19
  have hr := e_246_19
  linear_combination hr

theorem publicBatchWrapper86_f4583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 3) = a (.wire 15 59) * a (.virt 2951) := by
  have c16143 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16144 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16145 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_247_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_0
  simp only [← c16143, ← c16144, ← c16145] at e_247_0
  have hr := e_247_0
  linear_combination hr

theorem publicBatchWrapper86_f4584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 7) = a (.wire 15 59) * a (.virt 2952) := by
  have c16146 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16147 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16148 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_247_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_1
  simp only [← c16146, ← c16147, ← c16148] at e_247_1
  have hr := e_247_1
  linear_combination hr

theorem publicBatchWrapper86_f4585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 11) = a (.wire 15 59) * a (.virt 2953) := by
  have c16149 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16150 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16151 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_247_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_2
  simp only [← c16149, ← c16150, ← c16151] at e_247_2
  have hr := e_247_2
  linear_combination hr

theorem publicBatchWrapper86_f4586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 15) = a (.wire 15 59) * a (.virt 2954) := by
  have c16152 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16153 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16154 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_247_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_3
  simp only [← c16152, ← c16153, ← c16154] at e_247_3
  have hr := e_247_3
  linear_combination hr

theorem publicBatchWrapper86_f4587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 19) = a (.wire 15 59) * a (.virt 2956) := by
  have c16155 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16156 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16157 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_247_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_4
  simp only [← c16155, ← c16156, ← c16157] at e_247_4
  have hr := e_247_4
  linear_combination hr

theorem publicBatchWrapper86_f4588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 23) = a (.wire 15 59) * a (.virt 2957) := by
  have c16158 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16159 := (publicBatchWrapper86_copies504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16160 := (publicBatchWrapper86_copies505 a h).1
  have e_247_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_5
  simp only [← c16158, ← c16159, ← c16160] at e_247_5
  have hr := e_247_5
  linear_combination hr

theorem publicBatchWrapper86_f4589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 27) = a (.wire 15 59) * a (.virt 2958) := by
  have c16161 := (publicBatchWrapper86_copies505 a h).2.1
  have c16162 := (publicBatchWrapper86_copies505 a h).2.2.1
  have c16163 := (publicBatchWrapper86_copies505 a h).2.2.2.1
  have e_247_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_6
  simp only [← c16161, ← c16162, ← c16163] at e_247_6
  have hr := e_247_6
  linear_combination hr

theorem publicBatchWrapper86_f4590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 31) = a (.wire 15 59) * a (.virt 2959) := by
  have c16164 := (publicBatchWrapper86_copies505 a h).2.2.2.2.1
  have c16165 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.1
  have c16166 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.1
  have e_247_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_7
  simp only [← c16164, ← c16165, ← c16166] at e_247_7
  have hr := e_247_7
  linear_combination hr

theorem publicBatchWrapper86_f4591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 35) = a (.wire 15 59) * a (.virt 2961) := by
  have c16167 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.1
  have c16168 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.1
  have c16169 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.1
  have e_247_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_8
  simp only [← c16167, ← c16168, ← c16169] at e_247_8
  have hr := e_247_8
  linear_combination hr

theorem publicBatchWrapper86_f4592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 39) = a (.wire 15 59) * a (.virt 2962) := by
  have c16170 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16171 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16172 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_247_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_9
  simp only [← c16170, ← c16171, ← c16172] at e_247_9
  have hr := e_247_9
  linear_combination hr

theorem publicBatchWrapper86_f4593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 43) = a (.wire 15 59) * a (.virt 2963) := by
  have c16173 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16174 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16175 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_247_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_10
  simp only [← c16173, ← c16174, ← c16175] at e_247_10
  have hr := e_247_10
  linear_combination hr

theorem publicBatchWrapper86_f4594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 47) = a (.wire 15 59) * a (.virt 2964) := by
  have c16176 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16177 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16178 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_247_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_11
  simp only [← c16176, ← c16177, ← c16178] at e_247_11
  have hr := e_247_11
  linear_combination hr

theorem publicBatchWrapper86_f4595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 51) = a (.wire 15 59) * a (.virt 2966) := by
  have c16179 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16180 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16181 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_247_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_12
  simp only [← c16179, ← c16180, ← c16181] at e_247_12
  have hr := e_247_12
  linear_combination hr

theorem publicBatchWrapper86_f4596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 55) = a (.wire 15 59) * a (.virt 2967) := by
  have c16182 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16183 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16184 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_247_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_13
  simp only [← c16182, ← c16183, ← c16184] at e_247_13
  have hr := e_247_13
  linear_combination hr

theorem publicBatchWrapper86_f4597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 59) = a (.wire 15 59) * a (.virt 2968) := by
  have c16185 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16186 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16187 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_247_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_14
  simp only [← c16185, ← c16186, ← c16187] at e_247_14
  have hr := e_247_14
  linear_combination hr

theorem publicBatchWrapper86_f4598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 63) = a (.wire 15 59) * a (.virt 2969) := by
  have c16188 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16189 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16190 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_247_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_15
  simp only [← c16188, ← c16189, ← c16190] at e_247_15
  have hr := e_247_15
  linear_combination hr

theorem publicBatchWrapper86_f4599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 67) = a (.wire 17 15) * a (.virt 3011) := by
  have c16191 := (publicBatchWrapper86_copies505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16192 := (publicBatchWrapper86_copies506 a h).1
  have c16193 := (publicBatchWrapper86_copies506 a h).2.1
  have e_247_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_16
  simp only [← c16191, ← c16192, ← c16193] at e_247_16
  have hr := e_247_16
  linear_combination hr

theorem publicBatchWrapper86_f4600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 71) = a (.wire 17 15) * a (.virt 3012) := by
  have c16194 := (publicBatchWrapper86_copies506 a h).2.2.1
  have c16195 := (publicBatchWrapper86_copies506 a h).2.2.2.1
  have c16196 := (publicBatchWrapper86_copies506 a h).2.2.2.2.1
  have e_247_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_17
  simp only [← c16194, ← c16195, ← c16196] at e_247_17
  have hr := e_247_17
  linear_combination hr

theorem publicBatchWrapper86_f4601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 75) = a (.wire 17 15) * a (.virt 3013) := by
  have c16197 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.1
  have c16198 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.1
  have c16199 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.1
  have e_247_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_18
  simp only [← c16197, ← c16198, ← c16199] at e_247_18
  have hr := e_247_18
  linear_combination hr

theorem publicBatchWrapper86_f4602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 247 79) = a (.wire 17 15) * a (.virt 3014) := by
  have c16200 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.1
  have c16201 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.1
  have c16202 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_247_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row247 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_247_19
  simp only [← c16200, ← c16201, ← c16202] at e_247_19
  have hr := e_247_19
  linear_combination hr

theorem publicBatchWrapper86_f4603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 3) = a (.wire 17 15) * a (.virt 3016) := by
  have c16203 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16204 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16205 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_248_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_0
  simp only [← c16203, ← c16204, ← c16205] at e_248_0
  have hr := e_248_0
  linear_combination hr

theorem publicBatchWrapper86_f4604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 7) = a (.wire 17 15) * a (.virt 3017) := by
  have c16206 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16207 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16208 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_248_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_1
  simp only [← c16206, ← c16207, ← c16208] at e_248_1
  have hr := e_248_1
  linear_combination hr

theorem publicBatchWrapper86_f4605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 11) = a (.wire 17 15) * a (.virt 3018) := by
  have c16209 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16210 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16211 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_248_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_2
  simp only [← c16209, ← c16210, ← c16211] at e_248_2
  have hr := e_248_2
  linear_combination hr

theorem publicBatchWrapper86_f4606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 15) = a (.wire 17 15) * a (.virt 3019) := by
  have c16212 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16213 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16214 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_248_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_3
  simp only [← c16212, ← c16213, ← c16214] at e_248_3
  have hr := e_248_3
  linear_combination hr

theorem publicBatchWrapper86_f4607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 19) = a (.wire 17 15) * a (.virt 3021) := by
  have c16215 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16216 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16217 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_248_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_4
  simp only [← c16215, ← c16216, ← c16217] at e_248_4
  have hr := e_248_4
  linear_combination hr

theorem publicBatchWrapper86_f4608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 23) = a (.wire 17 15) * a (.virt 3022) := by
  have c16218 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16219 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16220 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_248_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_5
  simp only [← c16218, ← c16219, ← c16220] at e_248_5
  have hr := e_248_5
  linear_combination hr

theorem publicBatchWrapper86_f4609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 27) = a (.wire 17 15) * a (.virt 3023) := by
  have c16221 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16222 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16223 := (publicBatchWrapper86_copies506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_248_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_6
  simp only [← c16221, ← c16222, ← c16223] at e_248_6
  have hr := e_248_6
  linear_combination hr

theorem publicBatchWrapper86_f4610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 31) = a (.wire 17 15) * a (.virt 3024) := by
  have c16224 := (publicBatchWrapper86_copies507 a h).1
  have c16225 := (publicBatchWrapper86_copies507 a h).2.1
  have c16226 := (publicBatchWrapper86_copies507 a h).2.2.1
  have e_248_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_7
  simp only [← c16224, ← c16225, ← c16226] at e_248_7
  have hr := e_248_7
  linear_combination hr

theorem publicBatchWrapper86_f4611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 35) = a (.wire 17 15) * a (.virt 3026) := by
  have c16227 := (publicBatchWrapper86_copies507 a h).2.2.2.1
  have c16228 := (publicBatchWrapper86_copies507 a h).2.2.2.2.1
  have c16229 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.1
  have e_248_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_8
  simp only [← c16227, ← c16228, ← c16229] at e_248_8
  have hr := e_248_8
  linear_combination hr

theorem publicBatchWrapper86_f4612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 39) = a (.wire 17 15) * a (.virt 3027) := by
  have c16230 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.1
  have c16231 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.1
  have c16232 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.1
  have e_248_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_9
  simp only [← c16230, ← c16231, ← c16232] at e_248_9
  have hr := e_248_9
  linear_combination hr

theorem publicBatchWrapper86_f4613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 43) = a (.wire 17 15) * a (.virt 3028) := by
  have c16233 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.1
  have c16234 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16235 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_248_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_10
  simp only [← c16233, ← c16234, ← c16235] at e_248_10
  have hr := e_248_10
  linear_combination hr

theorem publicBatchWrapper86_f4614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 47) = a (.wire 17 15) * a (.virt 3029) := by
  have c16236 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16237 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16238 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_248_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_11
  simp only [← c16236, ← c16237, ← c16238] at e_248_11
  have hr := e_248_11
  linear_combination hr

theorem publicBatchWrapper86_f4615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 51) = a (.wire 17 15) * a (.virt 3031) := by
  have c16239 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16240 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16241 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_248_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_12
  simp only [← c16239, ← c16240, ← c16241] at e_248_12
  have hr := e_248_12
  linear_combination hr

theorem publicBatchWrapper86_f4616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 55) = a (.wire 17 15) * a (.virt 3032) := by
  have c16242 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16243 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16244 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_248_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_13
  simp only [← c16242, ← c16243, ← c16244] at e_248_13
  have hr := e_248_13
  linear_combination hr

theorem publicBatchWrapper86_f4617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 59) = a (.wire 17 15) * a (.virt 3033) := by
  have c16245 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16246 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16247 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_248_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_14
  simp only [← c16245, ← c16246, ← c16247] at e_248_14
  have hr := e_248_14
  linear_combination hr

theorem publicBatchWrapper86_f4618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 63) = a (.wire 17 15) * a (.virt 3034) := by
  have c16248 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16249 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16250 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_248_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_15
  simp only [← c16248, ← c16249, ← c16250] at e_248_15
  have hr := e_248_15
  linear_combination hr

theorem publicBatchWrapper86_f4619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 67) = a (.wire 17 15) * a (.virt 3036) := by
  have c16251 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16252 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16253 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_248_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_16
  simp only [← c16251, ← c16252, ← c16253] at e_248_16
  have hr := e_248_16
  linear_combination hr

theorem publicBatchWrapper86_f4620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 71) = a (.wire 17 15) * a (.virt 3037) := by
  have c16254 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16255 := (publicBatchWrapper86_copies507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16256 := (publicBatchWrapper86_copies508 a h).1
  have e_248_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_17
  simp only [← c16254, ← c16255, ← c16256] at e_248_17
  have hr := e_248_17
  linear_combination hr

theorem publicBatchWrapper86_f4621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 75) = a (.wire 17 15) * a (.virt 3038) := by
  have c16257 := (publicBatchWrapper86_copies508 a h).2.1
  have c16258 := (publicBatchWrapper86_copies508 a h).2.2.1
  have c16259 := (publicBatchWrapper86_copies508 a h).2.2.2.1
  have e_248_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_18
  simp only [← c16257, ← c16258, ← c16259] at e_248_18
  have hr := e_248_18
  linear_combination hr

theorem publicBatchWrapper86_f4622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 248 79) = a (.wire 17 15) * a (.virt 3039) := by
  have c16260 := (publicBatchWrapper86_copies508 a h).2.2.2.2.1
  have c16261 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.1
  have c16262 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.1
  have e_248_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row248 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_248_19
  simp only [← c16260, ← c16261, ← c16262] at e_248_19
  have hr := e_248_19
  linear_combination hr

theorem publicBatchWrapper86_f4623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 3) = a (.wire 17 15) * a (.virt 3041) := by
  have c16263 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.1
  have c16264 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.1
  have c16265 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.1
  have e_249_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_0
  simp only [← c16263, ← c16264, ← c16265] at e_249_0
  have hr := e_249_0
  linear_combination hr

theorem publicBatchWrapper86_f4624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 7) = a (.wire 17 15) * a (.virt 3042) := by
  have c16266 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16267 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16268 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_249_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_1
  simp only [← c16266, ← c16267, ← c16268] at e_249_1
  have hr := e_249_1
  linear_combination hr

theorem publicBatchWrapper86_f4625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 11) = a (.wire 17 15) * a (.virt 3043) := by
  have c16269 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16270 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16271 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_249_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_2
  simp only [← c16269, ← c16270, ← c16271] at e_249_2
  have hr := e_249_2
  linear_combination hr

theorem publicBatchWrapper86_f4626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 15) = a (.wire 17 15) * a (.virt 3044) := by
  have c16272 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16273 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16274 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_249_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_3
  simp only [← c16272, ← c16273, ← c16274] at e_249_3
  have hr := e_249_3
  linear_combination hr

theorem publicBatchWrapper86_f4627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 19) = a (.wire 17 15) * a (.virt 3046) := by
  have c16275 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16276 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16277 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_249_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_4
  simp only [← c16275, ← c16276, ← c16277] at e_249_4
  have hr := e_249_4
  linear_combination hr

theorem publicBatchWrapper86_f4628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 23) = a (.wire 17 15) * a (.virt 3047) := by
  have c16278 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16279 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16280 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_249_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_5
  simp only [← c16278, ← c16279, ← c16280] at e_249_5
  have hr := e_249_5
  linear_combination hr

theorem publicBatchWrapper86_f4629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 27) = a (.wire 17 15) * a (.virt 3048) := by
  have c16281 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16282 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16283 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_249_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_6
  simp only [← c16281, ← c16282, ← c16283] at e_249_6
  have hr := e_249_6
  linear_combination hr

theorem publicBatchWrapper86_f4630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 31) = a (.wire 17 15) * a (.virt 3049) := by
  have c16284 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16285 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16286 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_249_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_7
  simp only [← c16284, ← c16285, ← c16286] at e_249_7
  have hr := e_249_7
  linear_combination hr

theorem publicBatchWrapper86_f4631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 35) = a (.wire 17 15) * a (.virt 3051) := by
  have c16287 := (publicBatchWrapper86_copies508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16288 := (publicBatchWrapper86_copies509 a h).1
  have c16289 := (publicBatchWrapper86_copies509 a h).2.1
  have e_249_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_8
  simp only [← c16287, ← c16288, ← c16289] at e_249_8
  have hr := e_249_8
  linear_combination hr

theorem publicBatchWrapper86_f4632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 39) = a (.wire 17 15) * a (.virt 3052) := by
  have c16290 := (publicBatchWrapper86_copies509 a h).2.2.1
  have c16291 := (publicBatchWrapper86_copies509 a h).2.2.2.1
  have c16292 := (publicBatchWrapper86_copies509 a h).2.2.2.2.1
  have e_249_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_9
  simp only [← c16290, ← c16291, ← c16292] at e_249_9
  have hr := e_249_9
  linear_combination hr

theorem publicBatchWrapper86_f4633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 43) = a (.wire 17 15) * a (.virt 3053) := by
  have c16293 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.1
  have c16294 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.1
  have c16295 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.1
  have e_249_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_10
  simp only [← c16293, ← c16294, ← c16295] at e_249_10
  have hr := e_249_10
  linear_combination hr

theorem publicBatchWrapper86_f4634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 47) = a (.wire 17 15) * a (.virt 3054) := by
  have c16296 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.1
  have c16297 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.1
  have c16298 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_249_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_11
  simp only [← c16296, ← c16297, ← c16298] at e_249_11
  have hr := e_249_11
  linear_combination hr

theorem publicBatchWrapper86_f4635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 51) = a (.wire 17 15) * a (.virt 3056) := by
  have c16299 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16300 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16301 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_249_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_12
  simp only [← c16299, ← c16300, ← c16301] at e_249_12
  have hr := e_249_12
  linear_combination hr

theorem publicBatchWrapper86_f4636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 55) = a (.wire 17 15) * a (.virt 3057) := by
  have c16302 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16303 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16304 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_249_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_13
  simp only [← c16302, ← c16303, ← c16304] at e_249_13
  have hr := e_249_13
  linear_combination hr

theorem publicBatchWrapper86_f4637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 59) = a (.wire 17 15) * a (.virt 3058) := by
  have c16305 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16306 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16307 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_249_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_14
  simp only [← c16305, ← c16306, ← c16307] at e_249_14
  have hr := e_249_14
  linear_combination hr

theorem publicBatchWrapper86_f4638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 63) = a (.wire 17 15) * a (.virt 3059) := by
  have c16308 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16309 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16310 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_249_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_15
  simp only [← c16308, ← c16309, ← c16310] at e_249_15
  have hr := e_249_15
  linear_combination hr

theorem publicBatchWrapper86_f4639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 67) = a (.wire 17 15) * a (.virt 3061) := by
  have c16311 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16312 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16313 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_249_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_16
  simp only [← c16311, ← c16312, ← c16313] at e_249_16
  have hr := e_249_16
  linear_combination hr

theorem publicBatchWrapper86_f4640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 71) = a (.wire 17 15) * a (.virt 3062) := by
  have c16314 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16315 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16316 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_249_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_17
  simp only [← c16314, ← c16315, ← c16316] at e_249_17
  have hr := e_249_17
  linear_combination hr

theorem publicBatchWrapper86_f4641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 75) = a (.wire 17 15) * a (.virt 3063) := by
  have c16317 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16318 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16319 := (publicBatchWrapper86_copies509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_249_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_18
  simp only [← c16317, ← c16318, ← c16319] at e_249_18
  have hr := e_249_18
  linear_combination hr

theorem publicBatchWrapper86_f4642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 249 79) = a (.wire 17 15) * a (.virt 3064) := by
  have c16320 := (publicBatchWrapper86_copies510 a h).1
  have c16321 := (publicBatchWrapper86_copies510 a h).2.1
  have c16322 := (publicBatchWrapper86_copies510 a h).2.2.1
  have e_249_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row249 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_249_19
  simp only [← c16320, ← c16321, ← c16322] at e_249_19
  have hr := e_249_19
  linear_combination hr

theorem publicBatchWrapper86_f4643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 3) = a (.wire 17 15) * a (.virt 3066) := by
  have c16323 := (publicBatchWrapper86_copies510 a h).2.2.2.1
  have c16324 := (publicBatchWrapper86_copies510 a h).2.2.2.2.1
  have c16325 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.1
  have e_250_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_0
  simp only [← c16323, ← c16324, ← c16325] at e_250_0
  have hr := e_250_0
  linear_combination hr

theorem publicBatchWrapper86_f4644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 7) = a (.wire 17 15) * a (.virt 3067) := by
  have c16326 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.1
  have c16327 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.1
  have c16328 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.1
  have e_250_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_1
  simp only [← c16326, ← c16327, ← c16328] at e_250_1
  have hr := e_250_1
  linear_combination hr

theorem publicBatchWrapper86_f4645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 11) = a (.wire 17 15) * a (.virt 3068) := by
  have c16329 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.1
  have c16330 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16331 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_250_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_2
  simp only [← c16329, ← c16330, ← c16331] at e_250_2
  have hr := e_250_2
  linear_combination hr

theorem publicBatchWrapper86_f4646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 15) = a (.wire 17 15) * a (.virt 3069) := by
  have c16332 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16333 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16334 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_250_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_3
  simp only [← c16332, ← c16333, ← c16334] at e_250_3
  have hr := e_250_3
  linear_combination hr

theorem publicBatchWrapper86_f4647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 19) = a (.wire 17 15) * a (.virt 3071) := by
  have c16335 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16336 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16337 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_250_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_4
  simp only [← c16335, ← c16336, ← c16337] at e_250_4
  have hr := e_250_4
  linear_combination hr

theorem publicBatchWrapper86_f4648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 23) = a (.wire 17 15) * a (.virt 3072) := by
  have c16338 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16339 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16340 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_250_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_5
  simp only [← c16338, ← c16339, ← c16340] at e_250_5
  have hr := e_250_5
  linear_combination hr

theorem publicBatchWrapper86_f4649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 27) = a (.wire 17 15) * a (.virt 3073) := by
  have c16341 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16342 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16343 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_250_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_6
  simp only [← c16341, ← c16342, ← c16343] at e_250_6
  have hr := e_250_6
  linear_combination hr

theorem publicBatchWrapper86_f4650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 31) = a (.wire 17 15) * a (.virt 3074) := by
  have c16344 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16345 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16346 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_250_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_7
  simp only [← c16344, ← c16345, ← c16346] at e_250_7
  have hr := e_250_7
  linear_combination hr

theorem publicBatchWrapper86_f4651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 35) = a (.wire 17 15) * a (.virt 3076) := by
  have c16347 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16348 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16349 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_250_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_8
  simp only [← c16347, ← c16348, ← c16349] at e_250_8
  have hr := e_250_8
  linear_combination hr

theorem publicBatchWrapper86_f4652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 39) = a (.wire 17 15) * a (.virt 3077) := by
  have c16350 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16351 := (publicBatchWrapper86_copies510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16352 := (publicBatchWrapper86_copies511 a h).1
  have e_250_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_9
  simp only [← c16350, ← c16351, ← c16352] at e_250_9
  have hr := e_250_9
  linear_combination hr

theorem publicBatchWrapper86_f4653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 43) = a (.wire 17 15) * a (.virt 3078) := by
  have c16353 := (publicBatchWrapper86_copies511 a h).2.1
  have c16354 := (publicBatchWrapper86_copies511 a h).2.2.1
  have c16355 := (publicBatchWrapper86_copies511 a h).2.2.2.1
  have e_250_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_10
  simp only [← c16353, ← c16354, ← c16355] at e_250_10
  have hr := e_250_10
  linear_combination hr

theorem publicBatchWrapper86_f4654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 47) = a (.wire 17 15) * a (.virt 3079) := by
  have c16356 := (publicBatchWrapper86_copies511 a h).2.2.2.2.1
  have c16357 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.1
  have c16358 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.1
  have e_250_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_11
  simp only [← c16356, ← c16357, ← c16358] at e_250_11
  have hr := e_250_11
  linear_combination hr

theorem publicBatchWrapper86_f4655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 51) = a (.wire 17 15) * a (.virt 3081) := by
  have c16359 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.1
  have c16360 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.1
  have c16361 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.1
  have e_250_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_12
  simp only [← c16359, ← c16360, ← c16361] at e_250_12
  have hr := e_250_12
  linear_combination hr

theorem publicBatchWrapper86_f4656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 55) = a (.wire 17 15) * a (.virt 3082) := by
  have c16362 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16363 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16364 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_250_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_13
  simp only [← c16362, ← c16363, ← c16364] at e_250_13
  have hr := e_250_13
  linear_combination hr

theorem publicBatchWrapper86_f4657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 59) = a (.wire 17 15) * a (.virt 3083) := by
  have c16365 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16366 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16367 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_250_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_14
  simp only [← c16365, ← c16366, ← c16367] at e_250_14
  have hr := e_250_14
  linear_combination hr

theorem publicBatchWrapper86_f4658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 63) = a (.wire 17 15) * a (.virt 3084) := by
  have c16368 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16369 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16370 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_250_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_15
  simp only [← c16368, ← c16369, ← c16370] at e_250_15
  have hr := e_250_15
  linear_combination hr

theorem publicBatchWrapper86_f4659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 67) = a (.wire 17 15) * a (.virt 3086) := by
  have c16371 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16372 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16373 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_250_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_16
  simp only [← c16371, ← c16372, ← c16373] at e_250_16
  have hr := e_250_16
  linear_combination hr

theorem publicBatchWrapper86_f4660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 71) = a (.wire 17 15) * a (.virt 3087) := by
  have c16374 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16375 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16376 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_250_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_17
  simp only [← c16374, ← c16375, ← c16376] at e_250_17
  have hr := e_250_17
  linear_combination hr

theorem publicBatchWrapper86_f4661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 75) = a (.wire 17 15) * a (.virt 3088) := by
  have c16377 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16378 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16379 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_250_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_18
  simp only [← c16377, ← c16378, ← c16379] at e_250_18
  have hr := e_250_18
  linear_combination hr

theorem publicBatchWrapper86_f4662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 250 79) = a (.wire 17 15) * a (.virt 3089) := by
  have c16380 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16381 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16382 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_250_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row250 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_250_19
  simp only [← c16380, ← c16381, ← c16382] at e_250_19
  have hr := e_250_19
  linear_combination hr

theorem publicBatchWrapper86_f4663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 3) = a (.wire 17 15) * a (.virt 3091) := by
  have c16383 := (publicBatchWrapper86_copies511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16384 := (publicBatchWrapper86_copies512 a h).1
  have c16385 := (publicBatchWrapper86_copies512 a h).2.1
  have e_251_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_0
  simp only [← c16383, ← c16384, ← c16385] at e_251_0
  have hr := e_251_0
  linear_combination hr

theorem publicBatchWrapper86_f4664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 7) = a (.wire 17 15) * a (.virt 3092) := by
  have c16386 := (publicBatchWrapper86_copies512 a h).2.2.1
  have c16387 := (publicBatchWrapper86_copies512 a h).2.2.2.1
  have c16388 := (publicBatchWrapper86_copies512 a h).2.2.2.2.1
  have e_251_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_1
  simp only [← c16386, ← c16387, ← c16388] at e_251_1
  have hr := e_251_1
  linear_combination hr

theorem publicBatchWrapper86_f4665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 11) = a (.wire 17 15) * a (.virt 3093) := by
  have c16389 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.1
  have c16390 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.1
  have c16391 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.1
  have e_251_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_2
  simp only [← c16389, ← c16390, ← c16391] at e_251_2
  have hr := e_251_2
  linear_combination hr

theorem publicBatchWrapper86_f4666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 15) = a (.wire 17 15) * a (.virt 3094) := by
  have c16392 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.1
  have c16393 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.1
  have c16394 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_251_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_3
  simp only [← c16392, ← c16393, ← c16394] at e_251_3
  have hr := e_251_3
  linear_combination hr

theorem publicBatchWrapper86_f4667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 19) = a (.wire 17 15) * a (.virt 3096) := by
  have c16395 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16396 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16397 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_251_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_4
  simp only [← c16395, ← c16396, ← c16397] at e_251_4
  have hr := e_251_4
  linear_combination hr

theorem publicBatchWrapper86_f4668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 23) = a (.wire 17 15) * a (.virt 3097) := by
  have c16398 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16399 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16400 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_251_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_5
  simp only [← c16398, ← c16399, ← c16400] at e_251_5
  have hr := e_251_5
  linear_combination hr

theorem publicBatchWrapper86_f4669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 27) = a (.wire 17 15) * a (.virt 3098) := by
  have c16401 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16402 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16403 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_251_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_6
  simp only [← c16401, ← c16402, ← c16403] at e_251_6
  have hr := e_251_6
  linear_combination hr

theorem publicBatchWrapper86_f4670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 31) = a (.wire 17 15) * a (.virt 3099) := by
  have c16404 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16405 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16406 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_251_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_7
  simp only [← c16404, ← c16405, ← c16406] at e_251_7
  have hr := e_251_7
  linear_combination hr

theorem publicBatchWrapper86_f4671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 35) = a (.wire 17 15) * a (.virt 3101) := by
  have c16407 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16408 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16409 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_251_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_8
  simp only [← c16407, ← c16408, ← c16409] at e_251_8
  have hr := e_251_8
  linear_combination hr

theorem publicBatchWrapper86_f4672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 39) = a (.wire 17 15) * a (.virt 3102) := by
  have c16410 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16411 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16412 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_251_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_9
  simp only [← c16410, ← c16411, ← c16412] at e_251_9
  have hr := e_251_9
  linear_combination hr

theorem publicBatchWrapper86_f4673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 43) = a (.wire 17 15) * a (.virt 3103) := by
  have c16413 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16414 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16415 := (publicBatchWrapper86_copies512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_251_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_10
  simp only [← c16413, ← c16414, ← c16415] at e_251_10
  have hr := e_251_10
  linear_combination hr

theorem publicBatchWrapper86_f4674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 47) = a (.wire 17 15) * a (.virt 3104) := by
  have c16416 := (publicBatchWrapper86_copies513 a h).1
  have c16417 := (publicBatchWrapper86_copies513 a h).2.1
  have c16418 := (publicBatchWrapper86_copies513 a h).2.2.1
  have e_251_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_11
  simp only [← c16416, ← c16417, ← c16418] at e_251_11
  have hr := e_251_11
  linear_combination hr

theorem publicBatchWrapper86_f4675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 51) = a (.wire 17 15) * a (.virt 3106) := by
  have c16419 := (publicBatchWrapper86_copies513 a h).2.2.2.1
  have c16420 := (publicBatchWrapper86_copies513 a h).2.2.2.2.1
  have c16421 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.1
  have e_251_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_12
  simp only [← c16419, ← c16420, ← c16421] at e_251_12
  have hr := e_251_12
  linear_combination hr

theorem publicBatchWrapper86_f4676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 55) = a (.wire 17 15) * a (.virt 3107) := by
  have c16422 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.1
  have c16423 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.1
  have c16424 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.1
  have e_251_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_13
  simp only [← c16422, ← c16423, ← c16424] at e_251_13
  have hr := e_251_13
  linear_combination hr

theorem publicBatchWrapper86_f4677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 59) = a (.wire 17 15) * a (.virt 3108) := by
  have c16425 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.1
  have c16426 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16427 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_251_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_14
  simp only [← c16425, ← c16426, ← c16427] at e_251_14
  have hr := e_251_14
  linear_combination hr

theorem publicBatchWrapper86_f4678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 63) = a (.wire 17 15) * a (.virt 3109) := by
  have c16428 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16429 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16430 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_251_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_15
  simp only [← c16428, ← c16429, ← c16430] at e_251_15
  have hr := e_251_15
  linear_combination hr

theorem publicBatchWrapper86_f4679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 67) = a (.wire 17 15) * a (.virt 3111) := by
  have c16431 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16432 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16433 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_251_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_16
  simp only [← c16431, ← c16432, ← c16433] at e_251_16
  have hr := e_251_16
  linear_combination hr

theorem publicBatchWrapper86_f4680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 71) = a (.wire 17 15) * a (.virt 3112) := by
  have c16434 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16435 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16436 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_251_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_17
  simp only [← c16434, ← c16435, ← c16436] at e_251_17
  have hr := e_251_17
  linear_combination hr

theorem publicBatchWrapper86_f4681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 75) = a (.wire 17 15) * a (.virt 3113) := by
  have c16437 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16438 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16439 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_251_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_18
  simp only [← c16437, ← c16438, ← c16439] at e_251_18
  have hr := e_251_18
  linear_combination hr

theorem publicBatchWrapper86_f4682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 251 79) = a (.wire 17 15) * a (.virt 3114) := by
  have c16440 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16441 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16442 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_251_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row251 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_251_19
  simp only [← c16440, ← c16441, ← c16442] at e_251_19
  have hr := e_251_19
  linear_combination hr

theorem publicBatchWrapper86_f4683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 3) = a (.wire 17 15) * a (.virt 3116) := by
  have c16443 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16444 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16445 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_252_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_0
  simp only [← c16443, ← c16444, ← c16445] at e_252_0
  have hr := e_252_0
  linear_combination hr

theorem publicBatchWrapper86_f4684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 7) = a (.wire 17 15) * a (.virt 3117) := by
  have c16446 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16447 := (publicBatchWrapper86_copies513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16448 := (publicBatchWrapper86_copies514 a h).1
  have e_252_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_1
  simp only [← c16446, ← c16447, ← c16448] at e_252_1
  have hr := e_252_1
  linear_combination hr

theorem publicBatchWrapper86_f4685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 11) = a (.wire 17 15) * a (.virt 3118) := by
  have c16449 := (publicBatchWrapper86_copies514 a h).2.1
  have c16450 := (publicBatchWrapper86_copies514 a h).2.2.1
  have c16451 := (publicBatchWrapper86_copies514 a h).2.2.2.1
  have e_252_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_2
  simp only [← c16449, ← c16450, ← c16451] at e_252_2
  have hr := e_252_2
  linear_combination hr

theorem publicBatchWrapper86_f4686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 15) = a (.wire 17 15) * a (.virt 3119) := by
  have c16452 := (publicBatchWrapper86_copies514 a h).2.2.2.2.1
  have c16453 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.1
  have c16454 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.1
  have e_252_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_3
  simp only [← c16452, ← c16453, ← c16454] at e_252_3
  have hr := e_252_3
  linear_combination hr

theorem publicBatchWrapper86_f4687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 19) = a (.wire 17 15) * a (.virt 3121) := by
  have c16455 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.1
  have c16456 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.1
  have c16457 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.1
  have e_252_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_4
  simp only [← c16455, ← c16456, ← c16457] at e_252_4
  have hr := e_252_4
  linear_combination hr

theorem publicBatchWrapper86_f4688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 23) = a (.wire 17 15) * a (.virt 3122) := by
  have c16458 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16459 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16460 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_252_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_5
  simp only [← c16458, ← c16459, ← c16460] at e_252_5
  have hr := e_252_5
  linear_combination hr

theorem publicBatchWrapper86_f4689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 27) = a (.wire 17 15) * a (.virt 3123) := by
  have c16461 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16462 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16463 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_252_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_6
  simp only [← c16461, ← c16462, ← c16463] at e_252_6
  have hr := e_252_6
  linear_combination hr

theorem publicBatchWrapper86_f4690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 31) = a (.wire 17 15) * a (.virt 3124) := by
  have c16464 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16465 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16466 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_252_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_7
  simp only [← c16464, ← c16465, ← c16466] at e_252_7
  have hr := e_252_7
  linear_combination hr

theorem publicBatchWrapper86_f4691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 35) = a (.wire 17 15) * a (.virt 3126) := by
  have c16467 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16468 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16469 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_252_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_8
  simp only [← c16467, ← c16468, ← c16469] at e_252_8
  have hr := e_252_8
  linear_combination hr

theorem publicBatchWrapper86_f4692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 39) = a (.wire 17 15) * a (.virt 3127) := by
  have c16470 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16471 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16472 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_252_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_9
  simp only [← c16470, ← c16471, ← c16472] at e_252_9
  have hr := e_252_9
  linear_combination hr

theorem publicBatchWrapper86_f4693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 43) = a (.wire 17 15) * a (.virt 3128) := by
  have c16473 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16474 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16475 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_252_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_10
  simp only [← c16473, ← c16474, ← c16475] at e_252_10
  have hr := e_252_10
  linear_combination hr

theorem publicBatchWrapper86_f4694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 47) = a (.wire 17 15) * a (.virt 3129) := by
  have c16476 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16477 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16478 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_252_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_11
  simp only [← c16476, ← c16477, ← c16478] at e_252_11
  have hr := e_252_11
  linear_combination hr

theorem publicBatchWrapper86_f4695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 51) = a (.wire 17 15) * a (.virt 3131) := by
  have c16479 := (publicBatchWrapper86_copies514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16480 := (publicBatchWrapper86_copies515 a h).1
  have c16481 := (publicBatchWrapper86_copies515 a h).2.1
  have e_252_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_12
  simp only [← c16479, ← c16480, ← c16481] at e_252_12
  have hr := e_252_12
  linear_combination hr

theorem publicBatchWrapper86_f4696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 55) = a (.wire 17 15) * a (.virt 3132) := by
  have c16482 := (publicBatchWrapper86_copies515 a h).2.2.1
  have c16483 := (publicBatchWrapper86_copies515 a h).2.2.2.1
  have c16484 := (publicBatchWrapper86_copies515 a h).2.2.2.2.1
  have e_252_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_13
  simp only [← c16482, ← c16483, ← c16484] at e_252_13
  have hr := e_252_13
  linear_combination hr

theorem publicBatchWrapper86_f4697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 59) = a (.wire 17 15) * a (.virt 3133) := by
  have c16485 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.1
  have c16486 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.1
  have c16487 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.1
  have e_252_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_14
  simp only [← c16485, ← c16486, ← c16487] at e_252_14
  have hr := e_252_14
  linear_combination hr

theorem publicBatchWrapper86_f4698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 63) = a (.wire 17 15) * a (.virt 3134) := by
  have c16488 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.1
  have c16489 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.1
  have c16490 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_252_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_15
  simp only [← c16488, ← c16489, ← c16490] at e_252_15
  have hr := e_252_15
  linear_combination hr

theorem publicBatchWrapper86_f4699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 67) = a (.wire 17 15) * a (.virt 3136) := by
  have c16491 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16492 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16493 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_252_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_16
  simp only [← c16491, ← c16492, ← c16493] at e_252_16
  have hr := e_252_16
  linear_combination hr

theorem publicBatchWrapper86_f4700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 71) = a (.wire 17 15) * a (.virt 3137) := by
  have c16494 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16495 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16496 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_252_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_17
  simp only [← c16494, ← c16495, ← c16496] at e_252_17
  have hr := e_252_17
  linear_combination hr

theorem publicBatchWrapper86_f4701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 75) = a (.wire 17 15) * a (.virt 3138) := by
  have c16497 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16498 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16499 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_252_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_18
  simp only [← c16497, ← c16498, ← c16499] at e_252_18
  have hr := e_252_18
  linear_combination hr

theorem publicBatchWrapper86_f4702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 252 79) = a (.wire 17 15) * a (.virt 3139) := by
  have c16500 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16501 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16502 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_252_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row252 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_252_19
  simp only [← c16500, ← c16501, ← c16502] at e_252_19
  have hr := e_252_19
  linear_combination hr

theorem publicBatchWrapper86_f4703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 3) = a (.wire 17 15) * a (.virt 3141) := by
  have c16503 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16504 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16505 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_253_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_0
  simp only [← c16503, ← c16504, ← c16505] at e_253_0
  have hr := e_253_0
  linear_combination hr

theorem publicBatchWrapper86_f4704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 7) = a (.wire 17 15) * a (.virt 3142) := by
  have c16506 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16507 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16508 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_253_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_1
  simp only [← c16506, ← c16507, ← c16508] at e_253_1
  have hr := e_253_1
  linear_combination hr

theorem publicBatchWrapper86_f4705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 11) = a (.wire 17 15) * a (.virt 3143) := by
  have c16509 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16510 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16511 := (publicBatchWrapper86_copies515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_253_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_2
  simp only [← c16509, ← c16510, ← c16511] at e_253_2
  have hr := e_253_2
  linear_combination hr

theorem publicBatchWrapper86_f4706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 15) = a (.wire 17 15) * a (.virt 3144) := by
  have c16512 := (publicBatchWrapper86_copies516 a h).1
  have c16513 := (publicBatchWrapper86_copies516 a h).2.1
  have c16514 := (publicBatchWrapper86_copies516 a h).2.2.1
  have e_253_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_3
  simp only [← c16512, ← c16513, ← c16514] at e_253_3
  have hr := e_253_3
  linear_combination hr

theorem publicBatchWrapper86_f4707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 19) = a (.wire 17 15) * a (.virt 3146) := by
  have c16515 := (publicBatchWrapper86_copies516 a h).2.2.2.1
  have c16516 := (publicBatchWrapper86_copies516 a h).2.2.2.2.1
  have c16517 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.1
  have e_253_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_4
  simp only [← c16515, ← c16516, ← c16517] at e_253_4
  have hr := e_253_4
  linear_combination hr

theorem publicBatchWrapper86_f4708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 23) = a (.wire 17 15) * a (.virt 3147) := by
  have c16518 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.1
  have c16519 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.1
  have c16520 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.1
  have e_253_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_5
  simp only [← c16518, ← c16519, ← c16520] at e_253_5
  have hr := e_253_5
  linear_combination hr

theorem publicBatchWrapper86_f4709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 27) = a (.wire 17 15) * a (.virt 3148) := by
  have c16521 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.1
  have c16522 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16523 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_253_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_6
  simp only [← c16521, ← c16522, ← c16523] at e_253_6
  have hr := e_253_6
  linear_combination hr

theorem publicBatchWrapper86_f4710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 31) = a (.wire 17 15) * a (.virt 3149) := by
  have c16524 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16525 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16526 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_253_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_7
  simp only [← c16524, ← c16525, ← c16526] at e_253_7
  have hr := e_253_7
  linear_combination hr

end Plonky2Spec.Generated
