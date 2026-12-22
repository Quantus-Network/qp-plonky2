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

theorem publicBatchWrapper86_f4826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 79) = a (.wire 13 31) * a (.virt 2352) := by
  have c27603 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27604 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27605 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_19
  simp only [← c27603, ← c27604, ← c27605] at e_428_19
  have hr := e_428_19
  linear_combination hr

theorem publicBatchWrapper86_f4827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 3) = a (.wire 13 31) * a (.virt 2353) := by
  have c27606 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27607 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27608 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_0
  simp only [← c27606, ← c27607, ← c27608] at e_429_0
  have hr := e_429_0
  linear_combination hr

theorem publicBatchWrapper86_f4828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 7) = a (.wire 13 31) * a (.virt 2354) := by
  have c27609 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27610 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27611 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_1
  simp only [← c27609, ← c27610, ← c27611] at e_429_1
  have hr := e_429_1
  linear_combination hr

theorem publicBatchWrapper86_f4829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 11) = a (.wire 13 31) * a (.virt 2355) := by
  have c27612 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27613 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27614 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_2
  simp only [← c27612, ← c27613, ← c27614] at e_429_2
  have hr := e_429_2
  linear_combination hr

theorem publicBatchWrapper86_f4830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 15) = a (.wire 13 31) * a (.virt 2356) := by
  have c27615 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27616 := (publicBatchWrapper86_copies863 a h).1
  have c27617 := (publicBatchWrapper86_copies863 a h).2.1
  have e_429_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_3
  simp only [← c27615, ← c27616, ← c27617] at e_429_3
  have hr := e_429_3
  linear_combination hr

theorem publicBatchWrapper86_f4831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 19) = a (.wire 13 31) * a (.virt 2357) := by
  have c27618 := (publicBatchWrapper86_copies863 a h).2.2.1
  have c27619 := (publicBatchWrapper86_copies863 a h).2.2.2.1
  have c27620 := (publicBatchWrapper86_copies863 a h).2.2.2.2.1
  have e_429_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_4
  simp only [← c27618, ← c27619, ← c27620] at e_429_4
  have hr := e_429_4
  linear_combination hr

theorem publicBatchWrapper86_f4832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 23) = a (.wire 13 31) * a (.virt 2358) := by
  have c27621 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.1
  have c27622 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.1
  have c27623 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.1
  have e_429_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_5
  simp only [← c27621, ← c27622, ← c27623] at e_429_5
  have hr := e_429_5
  linear_combination hr

theorem publicBatchWrapper86_f4833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 27) = a (.wire 13 31) * a (.virt 2359) := by
  have c27624 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.1
  have c27625 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.1
  have c27626 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_429_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_6
  simp only [← c27624, ← c27625, ← c27626] at e_429_6
  have hr := e_429_6
  linear_combination hr

theorem publicBatchWrapper86_f4834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 31) = a (.wire 13 31) * a (.virt 2360) := by
  have c27627 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27628 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27629 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_7
  simp only [← c27627, ← c27628, ← c27629] at e_429_7
  have hr := e_429_7
  linear_combination hr

theorem publicBatchWrapper86_f4835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 35) = a (.wire 13 31) * a (.virt 2361) := by
  have c27630 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27631 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27632 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_8
  simp only [← c27630, ← c27631, ← c27632] at e_429_8
  have hr := e_429_8
  linear_combination hr

theorem publicBatchWrapper86_f4836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 39) = a (.wire 13 31) * a (.virt 2362) := by
  have c27633 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27634 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27635 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_9
  simp only [← c27633, ← c27634, ← c27635] at e_429_9
  have hr := e_429_9
  linear_combination hr

theorem publicBatchWrapper86_f4837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 43) = a (.wire 13 31) * a (.virt 2363) := by
  have c27636 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27637 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27638 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_10
  simp only [← c27636, ← c27637, ← c27638] at e_429_10
  have hr := e_429_10
  linear_combination hr

theorem publicBatchWrapper86_f4838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 47) = a (.wire 13 31) * a (.virt 2364) := by
  have c27639 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27640 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27641 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_11
  simp only [← c27639, ← c27640, ← c27641] at e_429_11
  have hr := e_429_11
  linear_combination hr

theorem publicBatchWrapper86_f4839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 51) = a (.wire 13 31) * a (.virt 2365) := by
  have c27642 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27643 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27644 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_12
  simp only [← c27642, ← c27643, ← c27644] at e_429_12
  have hr := e_429_12
  linear_combination hr

theorem publicBatchWrapper86_f4840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 55) = a (.wire 13 31) * a (.virt 2366) := by
  have c27645 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27646 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27647 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_429_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_13
  simp only [← c27645, ← c27646, ← c27647] at e_429_13
  have hr := e_429_13
  linear_combination hr

theorem publicBatchWrapper86_f4841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 59) = a (.wire 13 31) * a (.virt 2367) := by
  have c27648 := (publicBatchWrapper86_copies864 a h).1
  have c27649 := (publicBatchWrapper86_copies864 a h).2.1
  have c27650 := (publicBatchWrapper86_copies864 a h).2.2.1
  have e_429_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_14
  simp only [← c27648, ← c27649, ← c27650] at e_429_14
  have hr := e_429_14
  linear_combination hr

theorem publicBatchWrapper86_f4842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 63) = a (.wire 13 31) * a (.virt 2368) := by
  have c27651 := (publicBatchWrapper86_copies864 a h).2.2.2.1
  have c27652 := (publicBatchWrapper86_copies864 a h).2.2.2.2.1
  have c27653 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.1
  have e_429_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_15
  simp only [← c27651, ← c27652, ← c27653] at e_429_15
  have hr := e_429_15
  linear_combination hr

theorem publicBatchWrapper86_f4843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 67) = a (.wire 13 31) * a (.virt 2369) := by
  have c27654 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.1
  have c27655 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.1
  have c27656 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.1
  have e_429_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_16
  simp only [← c27654, ← c27655, ← c27656] at e_429_16
  have hr := e_429_16
  linear_combination hr

theorem publicBatchWrapper86_f4844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 71) = a (.wire 13 67) * a (.virt 2410) := by
  have c27657 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.1
  have c27658 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27659 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_17
  simp only [← c27657, ← c27658, ← c27659] at e_429_17
  have hr := e_429_17
  linear_combination hr

theorem publicBatchWrapper86_f4845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 75) = a (.wire 13 67) * a (.virt 2411) := by
  have c27660 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27661 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27662 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_18
  simp only [← c27660, ← c27661, ← c27662] at e_429_18
  have hr := e_429_18
  linear_combination hr

theorem publicBatchWrapper86_f4846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 79) = a (.wire 13 67) * a (.virt 2412) := by
  have c27663 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27664 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27665 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_19
  simp only [← c27663, ← c27664, ← c27665] at e_429_19
  have hr := e_429_19
  linear_combination hr

theorem publicBatchWrapper86_f4847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 3) = a (.wire 13 67) * a (.virt 2413) := by
  have c27666 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27667 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27668 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_0
  simp only [← c27666, ← c27667, ← c27668] at e_430_0
  have hr := e_430_0
  linear_combination hr

theorem publicBatchWrapper86_f4848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 7) = a (.wire 13 67) * a (.virt 2414) := by
  have c27669 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27670 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27671 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_1
  simp only [← c27669, ← c27670, ← c27671] at e_430_1
  have hr := e_430_1
  linear_combination hr

theorem publicBatchWrapper86_f4849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 11) = a (.wire 13 67) * a (.virt 2415) := by
  have c27672 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27673 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27674 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_2
  simp only [← c27672, ← c27673, ← c27674] at e_430_2
  have hr := e_430_2
  linear_combination hr

theorem publicBatchWrapper86_f4850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 15) = a (.wire 13 67) * a (.virt 2416) := by
  have c27675 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27676 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27677 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_3
  simp only [← c27675, ← c27676, ← c27677] at e_430_3
  have hr := e_430_3
  linear_combination hr

theorem publicBatchWrapper86_f4851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 19) = a (.wire 13 67) * a (.virt 2417) := by
  have c27678 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27679 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27680 := (publicBatchWrapper86_copies865 a h).1
  have e_430_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_4
  simp only [← c27678, ← c27679, ← c27680] at e_430_4
  have hr := e_430_4
  linear_combination hr

theorem publicBatchWrapper86_f4852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 23) = a (.wire 13 67) * a (.virt 2418) := by
  have c27681 := (publicBatchWrapper86_copies865 a h).2.1
  have c27682 := (publicBatchWrapper86_copies865 a h).2.2.1
  have c27683 := (publicBatchWrapper86_copies865 a h).2.2.2.1
  have e_430_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_5
  simp only [← c27681, ← c27682, ← c27683] at e_430_5
  have hr := e_430_5
  linear_combination hr

theorem publicBatchWrapper86_f4853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 27) = a (.wire 13 67) * a (.virt 2419) := by
  have c27684 := (publicBatchWrapper86_copies865 a h).2.2.2.2.1
  have c27685 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.1
  have c27686 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.1
  have e_430_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_6
  simp only [← c27684, ← c27685, ← c27686] at e_430_6
  have hr := e_430_6
  linear_combination hr

theorem publicBatchWrapper86_f4854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 31) = a (.wire 13 67) * a (.virt 2420) := by
  have c27687 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.1
  have c27688 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.1
  have c27689 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.1
  have e_430_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_7
  simp only [← c27687, ← c27688, ← c27689] at e_430_7
  have hr := e_430_7
  linear_combination hr

theorem publicBatchWrapper86_f4855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 35) = a (.wire 13 67) * a (.virt 2421) := by
  have c27690 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27691 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27692 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_8
  simp only [← c27690, ← c27691, ← c27692] at e_430_8
  have hr := e_430_8
  linear_combination hr

theorem publicBatchWrapper86_f4856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 39) = a (.wire 13 67) * a (.virt 2422) := by
  have c27693 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27694 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27695 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_9
  simp only [← c27693, ← c27694, ← c27695] at e_430_9
  have hr := e_430_9
  linear_combination hr

theorem publicBatchWrapper86_f4857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 43) = a (.wire 13 67) * a (.virt 2423) := by
  have c27696 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27697 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27698 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_10
  simp only [← c27696, ← c27697, ← c27698] at e_430_10
  have hr := e_430_10
  linear_combination hr

theorem publicBatchWrapper86_f4858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 47) = a (.wire 13 67) * a (.virt 2424) := by
  have c27699 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27700 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27701 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_11
  simp only [← c27699, ← c27700, ← c27701] at e_430_11
  have hr := e_430_11
  linear_combination hr

theorem publicBatchWrapper86_f4859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 51) = a (.wire 13 67) * a (.virt 2425) := by
  have c27702 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27703 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27704 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_12
  simp only [← c27702, ← c27703, ← c27704] at e_430_12
  have hr := e_430_12
  linear_combination hr

theorem publicBatchWrapper86_f4860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 55) = a (.wire 13 67) * a (.virt 2426) := by
  have c27705 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27706 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27707 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_13
  simp only [← c27705, ← c27706, ← c27707] at e_430_13
  have hr := e_430_13
  linear_combination hr

theorem publicBatchWrapper86_f4861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 59) = a (.wire 13 67) * a (.virt 2427) := by
  have c27708 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27709 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27710 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_14
  simp only [← c27708, ← c27709, ← c27710] at e_430_14
  have hr := e_430_14
  linear_combination hr

theorem publicBatchWrapper86_f4862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 63) = a (.wire 13 67) * a (.virt 2428) := by
  have c27711 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27712 := (publicBatchWrapper86_copies866 a h).1
  have c27713 := (publicBatchWrapper86_copies866 a h).2.1
  have e_430_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_15
  simp only [← c27711, ← c27712, ← c27713] at e_430_15
  have hr := e_430_15
  linear_combination hr

theorem publicBatchWrapper86_f4863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 67) = a (.wire 13 67) * a (.virt 2429) := by
  have c27714 := (publicBatchWrapper86_copies866 a h).2.2.1
  have c27715 := (publicBatchWrapper86_copies866 a h).2.2.2.1
  have c27716 := (publicBatchWrapper86_copies866 a h).2.2.2.2.1
  have e_430_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_16
  simp only [← c27714, ← c27715, ← c27716] at e_430_16
  have hr := e_430_16
  linear_combination hr

theorem publicBatchWrapper86_f4864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 71) = a (.wire 13 67) * a (.virt 2430) := by
  have c27717 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.1
  have c27718 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.1
  have c27719 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.1
  have e_430_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_17
  simp only [← c27717, ← c27718, ← c27719] at e_430_17
  have hr := e_430_17
  linear_combination hr

theorem publicBatchWrapper86_f4865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 75) = a (.wire 13 67) * a (.virt 2431) := by
  have c27720 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.1
  have c27721 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.1
  have c27722 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_430_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_18
  simp only [← c27720, ← c27721, ← c27722] at e_430_18
  have hr := e_430_18
  linear_combination hr

theorem publicBatchWrapper86_f4866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 79) = a (.wire 13 67) * a (.virt 2432) := by
  have c27723 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27724 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27725 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_19
  simp only [← c27723, ← c27724, ← c27725] at e_430_19
  have hr := e_430_19
  linear_combination hr

theorem publicBatchWrapper86_f4867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 3) = a (.wire 13 67) * a (.virt 2433) := by
  have c27726 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27727 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27728 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_0
  simp only [← c27726, ← c27727, ← c27728] at e_431_0
  have hr := e_431_0
  linear_combination hr

theorem publicBatchWrapper86_f4868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 7) = a (.wire 13 67) * a (.virt 2434) := by
  have c27729 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27730 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27731 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_1
  simp only [← c27729, ← c27730, ← c27731] at e_431_1
  have hr := e_431_1
  linear_combination hr

theorem publicBatchWrapper86_f4869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 11) = a (.wire 13 67) * a (.virt 2435) := by
  have c27732 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27733 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27734 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_2
  simp only [← c27732, ← c27733, ← c27734] at e_431_2
  have hr := e_431_2
  linear_combination hr

theorem publicBatchWrapper86_f4870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 15) = a (.wire 13 67) * a (.virt 2436) := by
  have c27735 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27736 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27737 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_3
  simp only [← c27735, ← c27736, ← c27737] at e_431_3
  have hr := e_431_3
  linear_combination hr

theorem publicBatchWrapper86_f4871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 19) = a (.wire 13 67) * a (.virt 2437) := by
  have c27738 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27739 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27740 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_4
  simp only [← c27738, ← c27739, ← c27740] at e_431_4
  have hr := e_431_4
  linear_combination hr

theorem publicBatchWrapper86_f4872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 23) = a (.wire 13 67) * a (.virt 2438) := by
  have c27741 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27742 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27743 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_431_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_5
  simp only [← c27741, ← c27742, ← c27743] at e_431_5
  have hr := e_431_5
  linear_combination hr

theorem publicBatchWrapper86_f4873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 27) = a (.wire 13 67) * a (.virt 2439) := by
  have c27744 := (publicBatchWrapper86_copies867 a h).1
  have c27745 := (publicBatchWrapper86_copies867 a h).2.1
  have c27746 := (publicBatchWrapper86_copies867 a h).2.2.1
  have e_431_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_6
  simp only [← c27744, ← c27745, ← c27746] at e_431_6
  have hr := e_431_6
  linear_combination hr

theorem publicBatchWrapper86_f4874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 31) = a (.wire 13 67) * a (.virt 2440) := by
  have c27747 := (publicBatchWrapper86_copies867 a h).2.2.2.1
  have c27748 := (publicBatchWrapper86_copies867 a h).2.2.2.2.1
  have c27749 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.1
  have e_431_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_7
  simp only [← c27747, ← c27748, ← c27749] at e_431_7
  have hr := e_431_7
  linear_combination hr

theorem publicBatchWrapper86_f4875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 35) = a (.wire 13 67) * a (.virt 2441) := by
  have c27750 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.1
  have c27751 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.1
  have c27752 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.1
  have e_431_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_8
  simp only [← c27750, ← c27751, ← c27752] at e_431_8
  have hr := e_431_8
  linear_combination hr

theorem publicBatchWrapper86_f4876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 39) = a (.wire 13 67) * a (.virt 2442) := by
  have c27753 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.1
  have c27754 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27755 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_9
  simp only [← c27753, ← c27754, ← c27755] at e_431_9
  have hr := e_431_9
  linear_combination hr

theorem publicBatchWrapper86_f4877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 43) = a (.wire 13 67) * a (.virt 2443) := by
  have c27756 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27757 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27758 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_10
  simp only [← c27756, ← c27757, ← c27758] at e_431_10
  have hr := e_431_10
  linear_combination hr

theorem publicBatchWrapper86_f4878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 47) = a (.wire 13 67) * a (.virt 2444) := by
  have c27759 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27760 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27761 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_11
  simp only [← c27759, ← c27760, ← c27761] at e_431_11
  have hr := e_431_11
  linear_combination hr

theorem publicBatchWrapper86_f4879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 51) = a (.wire 13 67) * a (.virt 2445) := by
  have c27762 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27763 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27764 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_12
  simp only [← c27762, ← c27763, ← c27764] at e_431_12
  have hr := e_431_12
  linear_combination hr

theorem publicBatchWrapper86_f4880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 55) = a (.wire 13 67) * a (.virt 2446) := by
  have c27765 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27766 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27767 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_13
  simp only [← c27765, ← c27766, ← c27767] at e_431_13
  have hr := e_431_13
  linear_combination hr

theorem publicBatchWrapper86_f4881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 59) = a (.wire 13 67) * a (.virt 2447) := by
  have c27768 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27769 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27770 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_14
  simp only [← c27768, ← c27769, ← c27770] at e_431_14
  have hr := e_431_14
  linear_combination hr

theorem publicBatchWrapper86_f4882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 63) = a (.wire 13 67) * a (.virt 2448) := by
  have c27771 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27772 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27773 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_15
  simp only [← c27771, ← c27772, ← c27773] at e_431_15
  have hr := e_431_15
  linear_combination hr

theorem publicBatchWrapper86_f4883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 67) = a (.wire 13 67) * a (.virt 2449) := by
  have c27774 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27775 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27776 := (publicBatchWrapper86_copies868 a h).1
  have e_431_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_16
  simp only [← c27774, ← c27775, ← c27776] at e_431_16
  have hr := e_431_16
  linear_combination hr

theorem publicBatchWrapper86_f4884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 71) = a (.wire 13 67) * a (.virt 2450) := by
  have c27777 := (publicBatchWrapper86_copies868 a h).2.1
  have c27778 := (publicBatchWrapper86_copies868 a h).2.2.1
  have c27779 := (publicBatchWrapper86_copies868 a h).2.2.2.1
  have e_431_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_17
  simp only [← c27777, ← c27778, ← c27779] at e_431_17
  have hr := e_431_17
  linear_combination hr

theorem publicBatchWrapper86_f4885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 75) = a (.wire 13 67) * a (.virt 2451) := by
  have c27780 := (publicBatchWrapper86_copies868 a h).2.2.2.2.1
  have c27781 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.1
  have c27782 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.1
  have e_431_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_18
  simp only [← c27780, ← c27781, ← c27782] at e_431_18
  have hr := e_431_18
  linear_combination hr

theorem publicBatchWrapper86_f4886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 79) = a (.wire 13 67) * a (.virt 2452) := by
  have c27783 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.1
  have c27784 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.1
  have c27785 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.1
  have e_431_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_19
  simp only [← c27783, ← c27784, ← c27785] at e_431_19
  have hr := e_431_19
  linear_combination hr

theorem publicBatchWrapper86_f4887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 3) = a (.wire 13 67) * a (.virt 2453) := by
  have c27786 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27787 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27788 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_0
  simp only [← c27786, ← c27787, ← c27788] at e_432_0
  have hr := e_432_0
  linear_combination hr

theorem publicBatchWrapper86_f4888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 7) = a (.wire 13 67) * a (.virt 2454) := by
  have c27789 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27790 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27791 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_1
  simp only [← c27789, ← c27790, ← c27791] at e_432_1
  have hr := e_432_1
  linear_combination hr

theorem publicBatchWrapper86_f4889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 11) = a (.wire 13 67) * a (.virt 2455) := by
  have c27792 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27793 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27794 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_2
  simp only [← c27792, ← c27793, ← c27794] at e_432_2
  have hr := e_432_2
  linear_combination hr

theorem publicBatchWrapper86_f4890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 15) = a (.wire 13 67) * a (.virt 2456) := by
  have c27795 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27796 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27797 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_3
  simp only [← c27795, ← c27796, ← c27797] at e_432_3
  have hr := e_432_3
  linear_combination hr

theorem publicBatchWrapper86_f4891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 19) = a (.wire 13 67) * a (.virt 2457) := by
  have c27798 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27799 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27800 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_4
  simp only [← c27798, ← c27799, ← c27800] at e_432_4
  have hr := e_432_4
  linear_combination hr

theorem publicBatchWrapper86_f4892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 23) = a (.wire 13 67) * a (.virt 2458) := by
  have c27801 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27802 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27803 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_5
  simp only [← c27801, ← c27802, ← c27803] at e_432_5
  have hr := e_432_5
  linear_combination hr

theorem publicBatchWrapper86_f4893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 27) = a (.wire 13 67) * a (.virt 2459) := by
  have c27804 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27805 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27806 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_6
  simp only [← c27804, ← c27805, ← c27806] at e_432_6
  have hr := e_432_6
  linear_combination hr

theorem publicBatchWrapper86_f4894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 31) = a (.wire 13 67) * a (.virt 2460) := by
  have c27807 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27808 := (publicBatchWrapper86_copies869 a h).1
  have c27809 := (publicBatchWrapper86_copies869 a h).2.1
  have e_432_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_7
  simp only [← c27807, ← c27808, ← c27809] at e_432_7
  have hr := e_432_7
  linear_combination hr

theorem publicBatchWrapper86_f4895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 35) = a (.wire 13 67) * a (.virt 2461) := by
  have c27810 := (publicBatchWrapper86_copies869 a h).2.2.1
  have c27811 := (publicBatchWrapper86_copies869 a h).2.2.2.1
  have c27812 := (publicBatchWrapper86_copies869 a h).2.2.2.2.1
  have e_432_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_8
  simp only [← c27810, ← c27811, ← c27812] at e_432_8
  have hr := e_432_8
  linear_combination hr

theorem publicBatchWrapper86_f4896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 39) = a (.wire 13 67) * a (.virt 2462) := by
  have c27813 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.1
  have c27814 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.1
  have c27815 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.1
  have e_432_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_9
  simp only [← c27813, ← c27814, ← c27815] at e_432_9
  have hr := e_432_9
  linear_combination hr

theorem publicBatchWrapper86_f4897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 43) = a (.wire 13 67) * a (.virt 2463) := by
  have c27816 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.1
  have c27817 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.1
  have c27818 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_432_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_10
  simp only [← c27816, ← c27817, ← c27818] at e_432_10
  have hr := e_432_10
  linear_combination hr

theorem publicBatchWrapper86_f4898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 47) = a (.wire 13 67) * a (.virt 2464) := by
  have c27819 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27820 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27821 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_11
  simp only [← c27819, ← c27820, ← c27821] at e_432_11
  have hr := e_432_11
  linear_combination hr

theorem publicBatchWrapper86_f4899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 51) = a (.wire 13 67) * a (.virt 2465) := by
  have c27822 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27823 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27824 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_12
  simp only [← c27822, ← c27823, ← c27824] at e_432_12
  have hr := e_432_12
  linear_combination hr

theorem publicBatchWrapper86_f4900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 55) = a (.wire 13 67) * a (.virt 2466) := by
  have c27825 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27826 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27827 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_13
  simp only [← c27825, ← c27826, ← c27827] at e_432_13
  have hr := e_432_13
  linear_combination hr

theorem publicBatchWrapper86_f4901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 59) = a (.wire 13 67) * a (.virt 2467) := by
  have c27828 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27829 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27830 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_14
  simp only [← c27828, ← c27829, ← c27830] at e_432_14
  have hr := e_432_14
  linear_combination hr

theorem publicBatchWrapper86_f4902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 63) = a (.wire 13 67) * a (.virt 2468) := by
  have c27831 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27832 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27833 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_15
  simp only [← c27831, ← c27832, ← c27833] at e_432_15
  have hr := e_432_15
  linear_combination hr

theorem publicBatchWrapper86_f4903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 67) = a (.wire 13 67) * a (.virt 2469) := by
  have c27834 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27835 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27836 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_16
  simp only [← c27834, ← c27835, ← c27836] at e_432_16
  have hr := e_432_16
  linear_combination hr

theorem publicBatchWrapper86_f4904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 71) = a (.wire 13 67) * a (.virt 2470) := by
  have c27837 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27838 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27839 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_432_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_17
  simp only [← c27837, ← c27838, ← c27839] at e_432_17
  have hr := e_432_17
  linear_combination hr

theorem publicBatchWrapper86_f4905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 75) = a (.wire 13 67) * a (.virt 2471) := by
  have c27840 := (publicBatchWrapper86_copies870 a h).1
  have c27841 := (publicBatchWrapper86_copies870 a h).2.1
  have c27842 := (publicBatchWrapper86_copies870 a h).2.2.1
  have e_432_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_18
  simp only [← c27840, ← c27841, ← c27842] at e_432_18
  have hr := e_432_18
  linear_combination hr

theorem publicBatchWrapper86_f4906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 79) = a (.wire 13 67) * a (.virt 2472) := by
  have c27843 := (publicBatchWrapper86_copies870 a h).2.2.2.1
  have c27844 := (publicBatchWrapper86_copies870 a h).2.2.2.2.1
  have c27845 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.1
  have e_432_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_19
  simp only [← c27843, ← c27844, ← c27845] at e_432_19
  have hr := e_432_19
  linear_combination hr

theorem publicBatchWrapper86_f4907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 3) = a (.wire 13 67) * a (.virt 2473) := by
  have c27846 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.1
  have c27847 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.1
  have c27848 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.1
  have e_433_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_0
  simp only [← c27846, ← c27847, ← c27848] at e_433_0
  have hr := e_433_0
  linear_combination hr

theorem publicBatchWrapper86_f4908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 7) = a (.wire 13 67) * a (.virt 2474) := by
  have c27849 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.1
  have c27850 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27851 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_1
  simp only [← c27849, ← c27850, ← c27851] at e_433_1
  have hr := e_433_1
  linear_combination hr

theorem publicBatchWrapper86_f4909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 11) = a (.wire 13 67) * a (.virt 2475) := by
  have c27852 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27853 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27854 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_2
  simp only [← c27852, ← c27853, ← c27854] at e_433_2
  have hr := e_433_2
  linear_combination hr

theorem publicBatchWrapper86_f4910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 15) = a (.wire 13 67) * a (.virt 2476) := by
  have c27855 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27856 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27857 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_3
  simp only [← c27855, ← c27856, ← c27857] at e_433_3
  have hr := e_433_3
  linear_combination hr

theorem publicBatchWrapper86_f4911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 19) = a (.wire 13 67) * a (.virt 2477) := by
  have c27858 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27859 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27860 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_4
  simp only [← c27858, ← c27859, ← c27860] at e_433_4
  have hr := e_433_4
  linear_combination hr

theorem publicBatchWrapper86_f4912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 23) = a (.wire 13 67) * a (.virt 2478) := by
  have c27861 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27862 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27863 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_5
  simp only [← c27861, ← c27862, ← c27863] at e_433_5
  have hr := e_433_5
  linear_combination hr

theorem publicBatchWrapper86_f4913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 27) = a (.wire 13 67) * a (.virt 2479) := by
  have c27864 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27865 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27866 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_6
  simp only [← c27864, ← c27865, ← c27866] at e_433_6
  have hr := e_433_6
  linear_combination hr

theorem publicBatchWrapper86_f4914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 31) = a (.wire 13 67) * a (.virt 2480) := by
  have c27867 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27868 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27869 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_7
  simp only [← c27867, ← c27868, ← c27869] at e_433_7
  have hr := e_433_7
  linear_combination hr

theorem publicBatchWrapper86_f4915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 35) = a (.wire 13 67) * a (.virt 2481) := by
  have c27870 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27871 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27872 := (publicBatchWrapper86_copies871 a h).1
  have e_433_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_8
  simp only [← c27870, ← c27871, ← c27872] at e_433_8
  have hr := e_433_8
  linear_combination hr

theorem publicBatchWrapper86_f4916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 39) = a (.wire 13 67) * a (.virt 2482) := by
  have c27873 := (publicBatchWrapper86_copies871 a h).2.1
  have c27874 := (publicBatchWrapper86_copies871 a h).2.2.1
  have c27875 := (publicBatchWrapper86_copies871 a h).2.2.2.1
  have e_433_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_9
  simp only [← c27873, ← c27874, ← c27875] at e_433_9
  have hr := e_433_9
  linear_combination hr

theorem publicBatchWrapper86_f4917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 43) = a (.wire 13 67) * a (.virt 2483) := by
  have c27876 := (publicBatchWrapper86_copies871 a h).2.2.2.2.1
  have c27877 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.1
  have c27878 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.1
  have e_433_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_10
  simp only [← c27876, ← c27877, ← c27878] at e_433_10
  have hr := e_433_10
  linear_combination hr

theorem publicBatchWrapper86_f4918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 47) = a (.wire 13 67) * a (.virt 2484) := by
  have c27879 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.1
  have c27880 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.1
  have c27881 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.1
  have e_433_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_11
  simp only [← c27879, ← c27880, ← c27881] at e_433_11
  have hr := e_433_11
  linear_combination hr

theorem publicBatchWrapper86_f4919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 51) = a (.wire 13 67) * a (.virt 2485) := by
  have c27882 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27883 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27884 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_12
  simp only [← c27882, ← c27883, ← c27884] at e_433_12
  have hr := e_433_12
  linear_combination hr

theorem publicBatchWrapper86_f4920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 55) = a (.wire 13 67) * a (.virt 2486) := by
  have c27885 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27886 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27887 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_13
  simp only [← c27885, ← c27886, ← c27887] at e_433_13
  have hr := e_433_13
  linear_combination hr

theorem publicBatchWrapper86_f4921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 59) = a (.wire 13 67) * a (.virt 2487) := by
  have c27888 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27889 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27890 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_14
  simp only [← c27888, ← c27889, ← c27890] at e_433_14
  have hr := e_433_14
  linear_combination hr

theorem publicBatchWrapper86_f4922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 63) = a (.wire 13 67) * a (.virt 2488) := by
  have c27891 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27892 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27893 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_15
  simp only [← c27891, ← c27892, ← c27893] at e_433_15
  have hr := e_433_15
  linear_combination hr

theorem publicBatchWrapper86_f4923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 67) = a (.wire 13 67) * a (.virt 2489) := by
  have c27894 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27895 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27896 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_16
  simp only [← c27894, ← c27895, ← c27896] at e_433_16
  have hr := e_433_16
  linear_combination hr

theorem publicBatchWrapper86_f4924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 71) = a (.wire 13 67) * a (.virt 2490) := by
  have c27897 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27898 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27899 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_17
  simp only [← c27897, ← c27898, ← c27899] at e_433_17
  have hr := e_433_17
  linear_combination hr

theorem publicBatchWrapper86_f4925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 75) = a (.wire 13 67) * a (.virt 2491) := by
  have c27900 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27901 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27902 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_18
  simp only [← c27900, ← c27901, ← c27902] at e_433_18
  have hr := e_433_18
  linear_combination hr

theorem publicBatchWrapper86_f4926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 79) = a (.wire 13 67) * a (.virt 2492) := by
  have c27903 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27904 := (publicBatchWrapper86_copies872 a h).1
  have c27905 := (publicBatchWrapper86_copies872 a h).2.1
  have e_433_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_19
  simp only [← c27903, ← c27904, ← c27905] at e_433_19
  have hr := e_433_19
  linear_combination hr

theorem publicBatchWrapper86_f4927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 3) = a (.wire 13 67) * a (.virt 2493) := by
  have c27906 := (publicBatchWrapper86_copies872 a h).2.2.1
  have c27907 := (publicBatchWrapper86_copies872 a h).2.2.2.1
  have c27908 := (publicBatchWrapper86_copies872 a h).2.2.2.2.1
  have e_434_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_0
  simp only [← c27906, ← c27907, ← c27908] at e_434_0
  have hr := e_434_0
  linear_combination hr

theorem publicBatchWrapper86_f4928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 7) = a (.wire 13 67) * a (.virt 2494) := by
  have c27909 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.1
  have c27910 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.1
  have c27911 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.1
  have e_434_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_1
  simp only [← c27909, ← c27910, ← c27911] at e_434_1
  have hr := e_434_1
  linear_combination hr

theorem publicBatchWrapper86_f4929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 11) = a (.wire 13 67) * a (.virt 2495) := by
  have c27912 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.1
  have c27913 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.1
  have c27914 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_434_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_2
  simp only [← c27912, ← c27913, ← c27914] at e_434_2
  have hr := e_434_2
  linear_combination hr

theorem publicBatchWrapper86_f4930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 15) = a (.wire 13 67) * a (.virt 2496) := by
  have c27915 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27916 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27917 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_3
  simp only [← c27915, ← c27916, ← c27917] at e_434_3
  have hr := e_434_3
  linear_combination hr

theorem publicBatchWrapper86_f4931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 19) = a (.wire 13 67) * a (.virt 2497) := by
  have c27918 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27919 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27920 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_4
  simp only [← c27918, ← c27919, ← c27920] at e_434_4
  have hr := e_434_4
  linear_combination hr

theorem publicBatchWrapper86_f4932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 23) = a (.wire 13 67) * a (.virt 2498) := by
  have c27921 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27922 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27923 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_5
  simp only [← c27921, ← c27922, ← c27923] at e_434_5
  have hr := e_434_5
  linear_combination hr

theorem publicBatchWrapper86_f4933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 27) = a (.wire 13 67) * a (.virt 2499) := by
  have c27924 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27925 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27926 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_6
  simp only [← c27924, ← c27925, ← c27926] at e_434_6
  have hr := e_434_6
  linear_combination hr

theorem publicBatchWrapper86_f4934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 31) = a (.wire 13 67) * a (.virt 2500) := by
  have c27927 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27928 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27929 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_7
  simp only [← c27927, ← c27928, ← c27929] at e_434_7
  have hr := e_434_7
  linear_combination hr

theorem publicBatchWrapper86_f4935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 35) = a (.wire 13 67) * a (.virt 2501) := by
  have c27930 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27931 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27932 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_8
  simp only [← c27930, ← c27931, ← c27932] at e_434_8
  have hr := e_434_8
  linear_combination hr

theorem publicBatchWrapper86_f4936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 39) = a (.wire 13 67) * a (.virt 2502) := by
  have c27933 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27934 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27935 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_434_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_9
  simp only [← c27933, ← c27934, ← c27935] at e_434_9
  have hr := e_434_9
  linear_combination hr

theorem publicBatchWrapper86_f4937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 43) = a (.wire 13 67) * a (.virt 2503) := by
  have c27936 := (publicBatchWrapper86_copies873 a h).1
  have c27937 := (publicBatchWrapper86_copies873 a h).2.1
  have c27938 := (publicBatchWrapper86_copies873 a h).2.2.1
  have e_434_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_10
  simp only [← c27936, ← c27937, ← c27938] at e_434_10
  have hr := e_434_10
  linear_combination hr

theorem publicBatchWrapper86_f4938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 47) = a (.wire 13 67) * a (.virt 2504) := by
  have c27939 := (publicBatchWrapper86_copies873 a h).2.2.2.1
  have c27940 := (publicBatchWrapper86_copies873 a h).2.2.2.2.1
  have c27941 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.1
  have e_434_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_11
  simp only [← c27939, ← c27940, ← c27941] at e_434_11
  have hr := e_434_11
  linear_combination hr

theorem publicBatchWrapper86_f4939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 51) = a (.wire 13 67) * a (.virt 2505) := by
  have c27942 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.1
  have c27943 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.1
  have c27944 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.1
  have e_434_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_12
  simp only [← c27942, ← c27943, ← c27944] at e_434_12
  have hr := e_434_12
  linear_combination hr

theorem publicBatchWrapper86_f4940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 55) = a (.wire 13 67) * a (.virt 2506) := by
  have c27945 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.1
  have c27946 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27947 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_13
  simp only [← c27945, ← c27946, ← c27947] at e_434_13
  have hr := e_434_13
  linear_combination hr

theorem publicBatchWrapper86_f4941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 59) = a (.wire 13 67) * a (.virt 2507) := by
  have c27948 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27949 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27950 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_14
  simp only [← c27948, ← c27949, ← c27950] at e_434_14
  have hr := e_434_14
  linear_combination hr

theorem publicBatchWrapper86_f4942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 63) = a (.wire 13 67) * a (.virt 2508) := by
  have c27951 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27952 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27953 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_15
  simp only [← c27951, ← c27952, ← c27953] at e_434_15
  have hr := e_434_15
  linear_combination hr

theorem publicBatchWrapper86_f4943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 67) = a (.wire 13 67) * a (.virt 2509) := by
  have c27954 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27955 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27956 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_16
  simp only [← c27954, ← c27955, ← c27956] at e_434_16
  have hr := e_434_16
  linear_combination hr

theorem publicBatchWrapper86_f4944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 71) = a (.wire 13 67) * a (.virt 2510) := by
  have c27957 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27958 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27959 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_17
  simp only [← c27957, ← c27958, ← c27959] at e_434_17
  have hr := e_434_17
  linear_combination hr

theorem publicBatchWrapper86_f4945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 75) = a (.wire 13 67) * a (.virt 2511) := by
  have c27960 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27961 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27962 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_18
  simp only [← c27960, ← c27961, ← c27962] at e_434_18
  have hr := e_434_18
  linear_combination hr

theorem publicBatchWrapper86_f4946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 79) = a (.wire 13 67) * a (.virt 2512) := by
  have c27963 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27964 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27965 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_19
  simp only [← c27963, ← c27964, ← c27965] at e_434_19
  have hr := e_434_19
  linear_combination hr

theorem publicBatchWrapper86_f4947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 3) = a (.wire 13 67) * a (.virt 2513) := by
  have c27966 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27967 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27968 := (publicBatchWrapper86_copies874 a h).1
  have e_435_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_0
  simp only [← c27966, ← c27967, ← c27968] at e_435_0
  have hr := e_435_0
  linear_combination hr

theorem publicBatchWrapper86_f4948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 7) = a (.wire 13 67) * a (.virt 2514) := by
  have c27969 := (publicBatchWrapper86_copies874 a h).2.1
  have c27970 := (publicBatchWrapper86_copies874 a h).2.2.1
  have c27971 := (publicBatchWrapper86_copies874 a h).2.2.2.1
  have e_435_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_1
  simp only [← c27969, ← c27970, ← c27971] at e_435_1
  have hr := e_435_1
  linear_combination hr

theorem publicBatchWrapper86_f4949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 11) = a (.wire 13 67) * a (.virt 2515) := by
  have c27972 := (publicBatchWrapper86_copies874 a h).2.2.2.2.1
  have c27973 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.1
  have c27974 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.1
  have e_435_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_2
  simp only [← c27972, ← c27973, ← c27974] at e_435_2
  have hr := e_435_2
  linear_combination hr

theorem publicBatchWrapper86_f4950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 15) = a (.wire 13 67) * a (.virt 2516) := by
  have c27975 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.1
  have c27976 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.1
  have c27977 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.1
  have e_435_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_3
  simp only [← c27975, ← c27976, ← c27977] at e_435_3
  have hr := e_435_3
  linear_combination hr

theorem publicBatchWrapper86_f4951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 19) = a (.wire 13 67) * a (.virt 2517) := by
  have c27978 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27979 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27980 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_4
  simp only [← c27978, ← c27979, ← c27980] at e_435_4
  have hr := e_435_4
  linear_combination hr

theorem publicBatchWrapper86_f4952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 23) = a (.wire 13 67) * a (.virt 2518) := by
  have c27981 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27982 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27983 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_5
  simp only [← c27981, ← c27982, ← c27983] at e_435_5
  have hr := e_435_5
  linear_combination hr

theorem publicBatchWrapper86_f4953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 27) = a (.wire 13 67) * a (.virt 2519) := by
  have c27984 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27985 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27986 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_6
  simp only [← c27984, ← c27985, ← c27986] at e_435_6
  have hr := e_435_6
  linear_combination hr

theorem publicBatchWrapper86_f4954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 31) = a (.wire 13 67) * a (.virt 2520) := by
  have c27987 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27988 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27989 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_7
  simp only [← c27987, ← c27988, ← c27989] at e_435_7
  have hr := e_435_7
  linear_combination hr

theorem publicBatchWrapper86_f4955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 35) = a (.wire 13 67) * a (.virt 2521) := by
  have c27990 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27991 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27992 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_8
  simp only [← c27990, ← c27991, ← c27992] at e_435_8
  have hr := e_435_8
  linear_combination hr

theorem publicBatchWrapper86_f4956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 39) = a (.wire 13 67) * a (.virt 2522) := by
  have c27993 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27994 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27995 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_9
  simp only [← c27993, ← c27994, ← c27995] at e_435_9
  have hr := e_435_9
  linear_combination hr

theorem publicBatchWrapper86_f4957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 43) = a (.wire 13 67) * a (.virt 2523) := by
  have c27996 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27997 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27998 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_10
  simp only [← c27996, ← c27997, ← c27998] at e_435_10
  have hr := e_435_10
  linear_combination hr

theorem publicBatchWrapper86_f4958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 47) = a (.wire 13 67) * a (.virt 2524) := by
  have c27999 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28000 := (publicBatchWrapper86_copies875 a h).1
  have c28001 := (publicBatchWrapper86_copies875 a h).2.1
  have e_435_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_11
  simp only [← c27999, ← c28000, ← c28001] at e_435_11
  have hr := e_435_11
  linear_combination hr

theorem publicBatchWrapper86_f4959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 51) = a (.wire 13 67) * a (.virt 2525) := by
  have c28002 := (publicBatchWrapper86_copies875 a h).2.2.1
  have c28003 := (publicBatchWrapper86_copies875 a h).2.2.2.1
  have c28004 := (publicBatchWrapper86_copies875 a h).2.2.2.2.1
  have e_435_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_12
  simp only [← c28002, ← c28003, ← c28004] at e_435_12
  have hr := e_435_12
  linear_combination hr

theorem publicBatchWrapper86_f4960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 55) = a (.wire 13 67) * a (.virt 2526) := by
  have c28005 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.1
  have c28006 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.1
  have c28007 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.1
  have e_435_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_13
  simp only [← c28005, ← c28006, ← c28007] at e_435_13
  have hr := e_435_13
  linear_combination hr

theorem publicBatchWrapper86_f4961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 59) = a (.wire 13 67) * a (.virt 2527) := by
  have c28008 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.1
  have c28009 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.1
  have c28010 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_435_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_14
  simp only [← c28008, ← c28009, ← c28010] at e_435_14
  have hr := e_435_14
  linear_combination hr

theorem publicBatchWrapper86_f4962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 63) = a (.wire 13 67) * a (.virt 2528) := by
  have c28011 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28012 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28013 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_15
  simp only [← c28011, ← c28012, ← c28013] at e_435_15
  have hr := e_435_15
  linear_combination hr

theorem publicBatchWrapper86_f4963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 67) = a (.wire 13 67) * a (.virt 2529) := by
  have c28014 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28015 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28016 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_16
  simp only [← c28014, ← c28015, ← c28016] at e_435_16
  have hr := e_435_16
  linear_combination hr

theorem publicBatchWrapper86_f4964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 71) = a (.wire 13 67) * a (.virt 2530) := by
  have c28017 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28018 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28019 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_17
  simp only [← c28017, ← c28018, ← c28019] at e_435_17
  have hr := e_435_17
  linear_combination hr

theorem publicBatchWrapper86_f4965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 75) = a (.wire 13 67) * a (.virt 2531) := by
  have c28020 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28021 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28022 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_18
  simp only [← c28020, ← c28021, ← c28022] at e_435_18
  have hr := e_435_18
  linear_combination hr

theorem publicBatchWrapper86_f4966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 79) = a (.wire 13 67) * a (.virt 2532) := by
  have c28023 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28024 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28025 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_19
  simp only [← c28023, ← c28024, ← c28025] at e_435_19
  have hr := e_435_19
  linear_combination hr

theorem publicBatchWrapper86_f4967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 3) = a (.wire 13 67) * a (.virt 2533) := by
  have c28026 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28027 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28028 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_0
  simp only [← c28026, ← c28027, ← c28028] at e_436_0
  have hr := e_436_0
  linear_combination hr

theorem publicBatchWrapper86_f4968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 7) = a (.wire 13 67) * a (.virt 2534) := by
  have c28029 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28030 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28031 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_436_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_1
  simp only [← c28029, ← c28030, ← c28031] at e_436_1
  have hr := e_436_1
  linear_combination hr

theorem publicBatchWrapper86_f4969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 11) = a (.wire 13 67) * a (.virt 2535) := by
  have c28032 := (publicBatchWrapper86_copies876 a h).1
  have c28033 := (publicBatchWrapper86_copies876 a h).2.1
  have c28034 := (publicBatchWrapper86_copies876 a h).2.2.1
  have e_436_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_2
  simp only [← c28032, ← c28033, ← c28034] at e_436_2
  have hr := e_436_2
  linear_combination hr

theorem publicBatchWrapper86_f4970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 15) = a (.wire 13 67) * a (.virt 2536) := by
  have c28035 := (publicBatchWrapper86_copies876 a h).2.2.2.1
  have c28036 := (publicBatchWrapper86_copies876 a h).2.2.2.2.1
  have c28037 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.1
  have e_436_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_3
  simp only [← c28035, ← c28036, ← c28037] at e_436_3
  have hr := e_436_3
  linear_combination hr

theorem publicBatchWrapper86_f4971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 19) = a (.wire 13 67) * a (.virt 2537) := by
  have c28038 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.1
  have c28039 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.1
  have c28040 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.1
  have e_436_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_4
  simp only [← c28038, ← c28039, ← c28040] at e_436_4
  have hr := e_436_4
  linear_combination hr

theorem publicBatchWrapper86_f4972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 23) = a (.wire 13 67) * a (.virt 2538) := by
  have c28041 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.1
  have c28042 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28043 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_5
  simp only [← c28041, ← c28042, ← c28043] at e_436_5
  have hr := e_436_5
  linear_combination hr

theorem publicBatchWrapper86_f4973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 27) = a (.wire 13 67) * a (.virt 2539) := by
  have c28044 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28045 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28046 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_6
  simp only [← c28044, ← c28045, ← c28046] at e_436_6
  have hr := e_436_6
  linear_combination hr

theorem publicBatchWrapper86_f4974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 31) = a (.wire 13 67) * a (.virt 2540) := by
  have c28047 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28048 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28049 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_7
  simp only [← c28047, ← c28048, ← c28049] at e_436_7
  have hr := e_436_7
  linear_combination hr

theorem publicBatchWrapper86_f4975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 35) = a (.wire 13 67) * a (.virt 2541) := by
  have c28050 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28051 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28052 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_8
  simp only [← c28050, ← c28051, ← c28052] at e_436_8
  have hr := e_436_8
  linear_combination hr

theorem publicBatchWrapper86_f4976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 39) = a (.wire 13 67) * a (.virt 2542) := by
  have c28053 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28054 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28055 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_9
  simp only [← c28053, ← c28054, ← c28055] at e_436_9
  have hr := e_436_9
  linear_combination hr

theorem publicBatchWrapper86_f4977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 43) = a (.wire 13 67) * a (.virt 2543) := by
  have c28056 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28057 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28058 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_10
  simp only [← c28056, ← c28057, ← c28058] at e_436_10
  have hr := e_436_10
  linear_combination hr

theorem publicBatchWrapper86_f4978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 47) = a (.wire 13 67) * a (.virt 2544) := by
  have c28059 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28060 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28061 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_11
  simp only [← c28059, ← c28060, ← c28061] at e_436_11
  have hr := e_436_11
  linear_combination hr

theorem publicBatchWrapper86_f4979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 51) = a (.wire 13 67) * a (.virt 2545) := by
  have c28062 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28063 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28064 := (publicBatchWrapper86_copies877 a h).1
  have e_436_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_12
  simp only [← c28062, ← c28063, ← c28064] at e_436_12
  have hr := e_436_12
  linear_combination hr

theorem publicBatchWrapper86_f4980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 55) = a (.wire 13 67) * a (.virt 2546) := by
  have c28065 := (publicBatchWrapper86_copies877 a h).2.1
  have c28066 := (publicBatchWrapper86_copies877 a h).2.2.1
  have c28067 := (publicBatchWrapper86_copies877 a h).2.2.2.1
  have e_436_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_13
  simp only [← c28065, ← c28066, ← c28067] at e_436_13
  have hr := e_436_13
  linear_combination hr

theorem publicBatchWrapper86_f4981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 59) = a (.wire 13 67) * a (.virt 2547) := by
  have c28068 := (publicBatchWrapper86_copies877 a h).2.2.2.2.1
  have c28069 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.1
  have c28070 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.1
  have e_436_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_14
  simp only [← c28068, ← c28069, ← c28070] at e_436_14
  have hr := e_436_14
  linear_combination hr

theorem publicBatchWrapper86_f4982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 63) = a (.wire 13 67) * a (.virt 2548) := by
  have c28071 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.1
  have c28072 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.1
  have c28073 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.1
  have e_436_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_15
  simp only [← c28071, ← c28072, ← c28073] at e_436_15
  have hr := e_436_15
  linear_combination hr

theorem publicBatchWrapper86_f4983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 67) = a (.wire 13 67) * a (.virt 2549) := by
  have c28074 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28075 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28076 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_16
  simp only [← c28074, ← c28075, ← c28076] at e_436_16
  have hr := e_436_16
  linear_combination hr

theorem publicBatchWrapper86_f4984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 71) = a (.wire 13 67) * a (.virt 2550) := by
  have c28077 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28078 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28079 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_17
  simp only [← c28077, ← c28078, ← c28079] at e_436_17
  have hr := e_436_17
  linear_combination hr

theorem publicBatchWrapper86_f4985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 75) = a (.wire 13 67) * a (.virt 2551) := by
  have c28080 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28081 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28082 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_18
  simp only [← c28080, ← c28081, ← c28082] at e_436_18
  have hr := e_436_18
  linear_combination hr

theorem publicBatchWrapper86_f4986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 79) = a (.wire 13 67) * a (.virt 2552) := by
  have c28083 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28084 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28085 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_19
  simp only [← c28083, ← c28084, ← c28085] at e_436_19
  have hr := e_436_19
  linear_combination hr

theorem publicBatchWrapper86_f4987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 3) = a (.wire 13 67) * a (.virt 2553) := by
  have c28086 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28087 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28088 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_0
  simp only [← c28086, ← c28087, ← c28088] at e_437_0
  have hr := e_437_0
  linear_combination hr

theorem publicBatchWrapper86_f4988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 7) = a (.wire 13 67) * a (.virt 2554) := by
  have c28089 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28090 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28091 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_1
  simp only [← c28089, ← c28090, ← c28091] at e_437_1
  have hr := e_437_1
  linear_combination hr

theorem publicBatchWrapper86_f4989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 11) = a (.wire 13 67) * a (.virt 2555) := by
  have c28092 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28093 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28094 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_2
  simp only [← c28092, ← c28093, ← c28094] at e_437_2
  have hr := e_437_2
  linear_combination hr

theorem publicBatchWrapper86_f4990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 15) = a (.wire 13 67) * a (.virt 2556) := by
  have c28095 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28096 := (publicBatchWrapper86_copies878 a h).1
  have c28097 := (publicBatchWrapper86_copies878 a h).2.1
  have e_437_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_3
  simp only [← c28095, ← c28096, ← c28097] at e_437_3
  have hr := e_437_3
  linear_combination hr

theorem publicBatchWrapper86_f4991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 19) = a (.wire 13 67) * a (.virt 2557) := by
  have c28098 := (publicBatchWrapper86_copies878 a h).2.2.1
  have c28099 := (publicBatchWrapper86_copies878 a h).2.2.2.1
  have c28100 := (publicBatchWrapper86_copies878 a h).2.2.2.2.1
  have e_437_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_4
  simp only [← c28098, ← c28099, ← c28100] at e_437_4
  have hr := e_437_4
  linear_combination hr

theorem publicBatchWrapper86_f4992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 23) = a (.wire 13 67) * a (.virt 2558) := by
  have c28101 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.1
  have c28102 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.1
  have c28103 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.1
  have e_437_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_5
  simp only [← c28101, ← c28102, ← c28103] at e_437_5
  have hr := e_437_5
  linear_combination hr

theorem publicBatchWrapper86_f4993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 27) = a (.wire 13 67) * a (.virt 2559) := by
  have c28104 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.1
  have c28105 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.1
  have c28106 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_437_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_6
  simp only [← c28104, ← c28105, ← c28106] at e_437_6
  have hr := e_437_6
  linear_combination hr

theorem publicBatchWrapper86_f4994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 31) = a (.wire 13 67) * a (.virt 2560) := by
  have c28107 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28108 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28109 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_7
  simp only [← c28107, ← c28108, ← c28109] at e_437_7
  have hr := e_437_7
  linear_combination hr

theorem publicBatchWrapper86_f4995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 35) = a (.wire 13 67) * a (.virt 2561) := by
  have c28110 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28111 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28112 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_8
  simp only [← c28110, ← c28111, ← c28112] at e_437_8
  have hr := e_437_8
  linear_combination hr

theorem publicBatchWrapper86_f4996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 39) = a (.wire 13 67) * a (.virt 2562) := by
  have c28113 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28114 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28115 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_9
  simp only [← c28113, ← c28114, ← c28115] at e_437_9
  have hr := e_437_9
  linear_combination hr

theorem publicBatchWrapper86_f4997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 43) = a (.wire 13 67) * a (.virt 2563) := by
  have c28116 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28117 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28118 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_10
  simp only [← c28116, ← c28117, ← c28118] at e_437_10
  have hr := e_437_10
  linear_combination hr

theorem publicBatchWrapper86_f4998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 47) = a (.wire 13 67) * a (.virt 2564) := by
  have c28119 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28120 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28121 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_11
  simp only [← c28119, ← c28120, ← c28121] at e_437_11
  have hr := e_437_11
  linear_combination hr

theorem publicBatchWrapper86_f4999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 51) = a (.wire 13 67) * a (.virt 2565) := by
  have c28122 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28123 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28124 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_12
  simp only [← c28122, ← c28123, ← c28124] at e_437_12
  have hr := e_437_12
  linear_combination hr

theorem publicBatchWrapper86_f5000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 55) = a (.wire 13 67) * a (.virt 2566) := by
  have c28125 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28126 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28127 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_437_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_13
  simp only [← c28125, ← c28126, ← c28127] at e_437_13
  have hr := e_437_13
  linear_combination hr

theorem publicBatchWrapper86_f5001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 59) = a (.wire 13 67) * a (.virt 2567) := by
  have c28128 := (publicBatchWrapper86_copies879 a h).1
  have c28129 := (publicBatchWrapper86_copies879 a h).2.1
  have c28130 := (publicBatchWrapper86_copies879 a h).2.2.1
  have e_437_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_14
  simp only [← c28128, ← c28129, ← c28130] at e_437_14
  have hr := e_437_14
  linear_combination hr

theorem publicBatchWrapper86_f5002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 63) = a (.wire 13 67) * a (.virt 2568) := by
  have c28131 := (publicBatchWrapper86_copies879 a h).2.2.2.1
  have c28132 := (publicBatchWrapper86_copies879 a h).2.2.2.2.1
  have c28133 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.1
  have e_437_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_15
  simp only [← c28131, ← c28132, ← c28133] at e_437_15
  have hr := e_437_15
  linear_combination hr

theorem publicBatchWrapper86_f5003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 67) = a (.wire 13 67) * a (.virt 2569) := by
  have c28134 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.1
  have c28135 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.1
  have c28136 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.1
  have e_437_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_16
  simp only [← c28134, ← c28135, ← c28136] at e_437_16
  have hr := e_437_16
  linear_combination hr

theorem publicBatchWrapper86_f5004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 71) = a (.wire 16 23) * a (.virt 2610) := by
  have c28137 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.1
  have c28138 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28139 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_17
  simp only [← c28137, ← c28138, ← c28139] at e_437_17
  have hr := e_437_17
  linear_combination hr

theorem publicBatchWrapper86_f5005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 75) = a (.wire 16 23) * a (.virt 2611) := by
  have c28140 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28141 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28142 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_18
  simp only [← c28140, ← c28141, ← c28142] at e_437_18
  have hr := e_437_18
  linear_combination hr

theorem publicBatchWrapper86_f5006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 79) = a (.wire 16 23) * a (.virt 2612) := by
  have c28143 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28144 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28145 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_19
  simp only [← c28143, ← c28144, ← c28145] at e_437_19
  have hr := e_437_19
  linear_combination hr

theorem publicBatchWrapper86_f5007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 3) = a (.wire 16 23) * a (.virt 2613) := by
  have c28146 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28147 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28148 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_0
  simp only [← c28146, ← c28147, ← c28148] at e_438_0
  have hr := e_438_0
  linear_combination hr

theorem publicBatchWrapper86_f5008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 7) = a (.wire 16 23) * a (.virt 2614) := by
  have c28149 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28150 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28151 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_1
  simp only [← c28149, ← c28150, ← c28151] at e_438_1
  have hr := e_438_1
  linear_combination hr

theorem publicBatchWrapper86_f5009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 11) = a (.wire 16 23) * a (.virt 2615) := by
  have c28152 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28153 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28154 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_2
  simp only [← c28152, ← c28153, ← c28154] at e_438_2
  have hr := e_438_2
  linear_combination hr

theorem publicBatchWrapper86_f5010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 15) = a (.wire 16 23) * a (.virt 2616) := by
  have c28155 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28156 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28157 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_3
  simp only [← c28155, ← c28156, ← c28157] at e_438_3
  have hr := e_438_3
  linear_combination hr

theorem publicBatchWrapper86_f5011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 19) = a (.wire 16 23) * a (.virt 2617) := by
  have c28158 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28159 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28160 := (publicBatchWrapper86_copies880 a h).1
  have e_438_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_4
  simp only [← c28158, ← c28159, ← c28160] at e_438_4
  have hr := e_438_4
  linear_combination hr

theorem publicBatchWrapper86_f5012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 23) = a (.wire 16 23) * a (.virt 2618) := by
  have c28161 := (publicBatchWrapper86_copies880 a h).2.1
  have c28162 := (publicBatchWrapper86_copies880 a h).2.2.1
  have c28163 := (publicBatchWrapper86_copies880 a h).2.2.2.1
  have e_438_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_5
  simp only [← c28161, ← c28162, ← c28163] at e_438_5
  have hr := e_438_5
  linear_combination hr

theorem publicBatchWrapper86_f5013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 27) = a (.wire 16 23) * a (.virt 2619) := by
  have c28164 := (publicBatchWrapper86_copies880 a h).2.2.2.2.1
  have c28165 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.1
  have c28166 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.1
  have e_438_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_6
  simp only [← c28164, ← c28165, ← c28166] at e_438_6
  have hr := e_438_6
  linear_combination hr

theorem publicBatchWrapper86_f5014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 31) = a (.wire 16 23) * a (.virt 2620) := by
  have c28167 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.1
  have c28168 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.1
  have c28169 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.1
  have e_438_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_7
  simp only [← c28167, ← c28168, ← c28169] at e_438_7
  have hr := e_438_7
  linear_combination hr

theorem publicBatchWrapper86_f5015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 35) = a (.wire 16 23) * a (.virt 2621) := by
  have c28170 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28171 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28172 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_8
  simp only [← c28170, ← c28171, ← c28172] at e_438_8
  have hr := e_438_8
  linear_combination hr

theorem publicBatchWrapper86_f5016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 39) = a (.wire 16 23) * a (.virt 2622) := by
  have c28173 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28174 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28175 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_9
  simp only [← c28173, ← c28174, ← c28175] at e_438_9
  have hr := e_438_9
  linear_combination hr

theorem publicBatchWrapper86_f5017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 43) = a (.wire 16 23) * a (.virt 2623) := by
  have c28176 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28177 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28178 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_10
  simp only [← c28176, ← c28177, ← c28178] at e_438_10
  have hr := e_438_10
  linear_combination hr

theorem publicBatchWrapper86_f5018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 47) = a (.wire 16 23) * a (.virt 2624) := by
  have c28179 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28180 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28181 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_11
  simp only [← c28179, ← c28180, ← c28181] at e_438_11
  have hr := e_438_11
  linear_combination hr

theorem publicBatchWrapper86_f5019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 51) = a (.wire 16 23) * a (.virt 2625) := by
  have c28182 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28183 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28184 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_12
  simp only [← c28182, ← c28183, ← c28184] at e_438_12
  have hr := e_438_12
  linear_combination hr

theorem publicBatchWrapper86_f5020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 55) = a (.wire 16 23) * a (.virt 2626) := by
  have c28185 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28186 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28187 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_13
  simp only [← c28185, ← c28186, ← c28187] at e_438_13
  have hr := e_438_13
  linear_combination hr

theorem publicBatchWrapper86_f5021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 59) = a (.wire 16 23) * a (.virt 2627) := by
  have c28188 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28189 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28190 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_14
  simp only [← c28188, ← c28189, ← c28190] at e_438_14
  have hr := e_438_14
  linear_combination hr

theorem publicBatchWrapper86_f5022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 63) = a (.wire 16 23) * a (.virt 2628) := by
  have c28191 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28192 := (publicBatchWrapper86_copies881 a h).1
  have c28193 := (publicBatchWrapper86_copies881 a h).2.1
  have e_438_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_15
  simp only [← c28191, ← c28192, ← c28193] at e_438_15
  have hr := e_438_15
  linear_combination hr

theorem publicBatchWrapper86_f5023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 67) = a (.wire 16 23) * a (.virt 2629) := by
  have c28194 := (publicBatchWrapper86_copies881 a h).2.2.1
  have c28195 := (publicBatchWrapper86_copies881 a h).2.2.2.1
  have c28196 := (publicBatchWrapper86_copies881 a h).2.2.2.2.1
  have e_438_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_16
  simp only [← c28194, ← c28195, ← c28196] at e_438_16
  have hr := e_438_16
  linear_combination hr

theorem publicBatchWrapper86_f5024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 71) = a (.wire 16 23) * a (.virt 2630) := by
  have c28197 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.1
  have c28198 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.1
  have c28199 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.1
  have e_438_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_17
  simp only [← c28197, ← c28198, ← c28199] at e_438_17
  have hr := e_438_17
  linear_combination hr

theorem publicBatchWrapper86_f5025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 75) = a (.wire 16 23) * a (.virt 2631) := by
  have c28200 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.1
  have c28201 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.1
  have c28202 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_438_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_18
  simp only [← c28200, ← c28201, ← c28202] at e_438_18
  have hr := e_438_18
  linear_combination hr

theorem publicBatchWrapper86_f5026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 79) = a (.wire 16 23) * a (.virt 2632) := by
  have c28203 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28204 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28205 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_19
  simp only [← c28203, ← c28204, ← c28205] at e_438_19
  have hr := e_438_19
  linear_combination hr

theorem publicBatchWrapper86_f5027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 3) = a (.wire 16 23) * a (.virt 2633) := by
  have c28206 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28207 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28208 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_0
  simp only [← c28206, ← c28207, ← c28208] at e_439_0
  have hr := e_439_0
  linear_combination hr

theorem publicBatchWrapper86_f5028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 7) = a (.wire 16 23) * a (.virt 2634) := by
  have c28209 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28210 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28211 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_1
  simp only [← c28209, ← c28210, ← c28211] at e_439_1
  have hr := e_439_1
  linear_combination hr

theorem publicBatchWrapper86_f5029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 11) = a (.wire 16 23) * a (.virt 2635) := by
  have c28212 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28213 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28214 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_2
  simp only [← c28212, ← c28213, ← c28214] at e_439_2
  have hr := e_439_2
  linear_combination hr

theorem publicBatchWrapper86_f5030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 15) = a (.wire 16 23) * a (.virt 2636) := by
  have c28215 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28216 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28217 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_3
  simp only [← c28215, ← c28216, ← c28217] at e_439_3
  have hr := e_439_3
  linear_combination hr

theorem publicBatchWrapper86_f5031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 19) = a (.wire 16 23) * a (.virt 2637) := by
  have c28218 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28219 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28220 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_4
  simp only [← c28218, ← c28219, ← c28220] at e_439_4
  have hr := e_439_4
  linear_combination hr

theorem publicBatchWrapper86_f5032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 23) = a (.wire 16 23) * a (.virt 2638) := by
  have c28221 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28222 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28223 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_439_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_5
  simp only [← c28221, ← c28222, ← c28223] at e_439_5
  have hr := e_439_5
  linear_combination hr

theorem publicBatchWrapper86_f5033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 27) = a (.wire 16 23) * a (.virt 2639) := by
  have c28224 := (publicBatchWrapper86_copies882 a h).1
  have c28225 := (publicBatchWrapper86_copies882 a h).2.1
  have c28226 := (publicBatchWrapper86_copies882 a h).2.2.1
  have e_439_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_6
  simp only [← c28224, ← c28225, ← c28226] at e_439_6
  have hr := e_439_6
  linear_combination hr

theorem publicBatchWrapper86_f5034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 31) = a (.wire 16 23) * a (.virt 2640) := by
  have c28227 := (publicBatchWrapper86_copies882 a h).2.2.2.1
  have c28228 := (publicBatchWrapper86_copies882 a h).2.2.2.2.1
  have c28229 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.1
  have e_439_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_7
  simp only [← c28227, ← c28228, ← c28229] at e_439_7
  have hr := e_439_7
  linear_combination hr

theorem publicBatchWrapper86_f5035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 35) = a (.wire 16 23) * a (.virt 2641) := by
  have c28230 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.1
  have c28231 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.1
  have c28232 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.1
  have e_439_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_8
  simp only [← c28230, ← c28231, ← c28232] at e_439_8
  have hr := e_439_8
  linear_combination hr

theorem publicBatchWrapper86_f5036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 39) = a (.wire 16 23) * a (.virt 2642) := by
  have c28233 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.1
  have c28234 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28235 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_9
  simp only [← c28233, ← c28234, ← c28235] at e_439_9
  have hr := e_439_9
  linear_combination hr

theorem publicBatchWrapper86_f5037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 43) = a (.wire 16 23) * a (.virt 2643) := by
  have c28236 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28237 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28238 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_10
  simp only [← c28236, ← c28237, ← c28238] at e_439_10
  have hr := e_439_10
  linear_combination hr

theorem publicBatchWrapper86_f5038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 47) = a (.wire 16 23) * a (.virt 2644) := by
  have c28239 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28240 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28241 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_11
  simp only [← c28239, ← c28240, ← c28241] at e_439_11
  have hr := e_439_11
  linear_combination hr

theorem publicBatchWrapper86_f5039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 51) = a (.wire 16 23) * a (.virt 2645) := by
  have c28242 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28243 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28244 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_12
  simp only [← c28242, ← c28243, ← c28244] at e_439_12
  have hr := e_439_12
  linear_combination hr

theorem publicBatchWrapper86_f5040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 55) = a (.wire 16 23) * a (.virt 2646) := by
  have c28245 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28246 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28247 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_13
  simp only [← c28245, ← c28246, ← c28247] at e_439_13
  have hr := e_439_13
  linear_combination hr

theorem publicBatchWrapper86_f5041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 59) = a (.wire 16 23) * a (.virt 2647) := by
  have c28248 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28249 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28250 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_14
  simp only [← c28248, ← c28249, ← c28250] at e_439_14
  have hr := e_439_14
  linear_combination hr

theorem publicBatchWrapper86_f5042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 63) = a (.wire 16 23) * a (.virt 2648) := by
  have c28251 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28252 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28253 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_15
  simp only [← c28251, ← c28252, ← c28253] at e_439_15
  have hr := e_439_15
  linear_combination hr

theorem publicBatchWrapper86_f5043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 67) = a (.wire 16 23) * a (.virt 2649) := by
  have c28254 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28255 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28256 := (publicBatchWrapper86_copies883 a h).1
  have e_439_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_16
  simp only [← c28254, ← c28255, ← c28256] at e_439_16
  have hr := e_439_16
  linear_combination hr

theorem publicBatchWrapper86_f5044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 71) = a (.wire 16 23) * a (.virt 2650) := by
  have c28257 := (publicBatchWrapper86_copies883 a h).2.1
  have c28258 := (publicBatchWrapper86_copies883 a h).2.2.1
  have c28259 := (publicBatchWrapper86_copies883 a h).2.2.2.1
  have e_439_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_17
  simp only [← c28257, ← c28258, ← c28259] at e_439_17
  have hr := e_439_17
  linear_combination hr

theorem publicBatchWrapper86_f5045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 75) = a (.wire 16 23) * a (.virt 2651) := by
  have c28260 := (publicBatchWrapper86_copies883 a h).2.2.2.2.1
  have c28261 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.1
  have c28262 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.1
  have e_439_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_18
  simp only [← c28260, ← c28261, ← c28262] at e_439_18
  have hr := e_439_18
  linear_combination hr

theorem publicBatchWrapper86_f5046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 79) = a (.wire 16 23) * a (.virt 2652) := by
  have c28263 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.1
  have c28264 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.1
  have c28265 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.1
  have e_439_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_19
  simp only [← c28263, ← c28264, ← c28265] at e_439_19
  have hr := e_439_19
  linear_combination hr

theorem publicBatchWrapper86_f5047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 3) = a (.wire 16 23) * a (.virt 2653) := by
  have c28266 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28267 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28268 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_0
  simp only [← c28266, ← c28267, ← c28268] at e_440_0
  have hr := e_440_0
  linear_combination hr

theorem publicBatchWrapper86_f5048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 7) = a (.wire 16 23) * a (.virt 2654) := by
  have c28269 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28270 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28271 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_1
  simp only [← c28269, ← c28270, ← c28271] at e_440_1
  have hr := e_440_1
  linear_combination hr

theorem publicBatchWrapper86_f5049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 11) = a (.wire 16 23) * a (.virt 2655) := by
  have c28272 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28273 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28274 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_2
  simp only [← c28272, ← c28273, ← c28274] at e_440_2
  have hr := e_440_2
  linear_combination hr

theorem publicBatchWrapper86_f5050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 15) = a (.wire 16 23) * a (.virt 2656) := by
  have c28275 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28276 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28277 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_3
  simp only [← c28275, ← c28276, ← c28277] at e_440_3
  have hr := e_440_3
  linear_combination hr

theorem publicBatchWrapper86_f5051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 19) = a (.wire 16 23) * a (.virt 2657) := by
  have c28278 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28279 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28280 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_4
  simp only [← c28278, ← c28279, ← c28280] at e_440_4
  have hr := e_440_4
  linear_combination hr

theorem publicBatchWrapper86_f5052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 23) = a (.wire 16 23) * a (.virt 2658) := by
  have c28281 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28282 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28283 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_5
  simp only [← c28281, ← c28282, ← c28283] at e_440_5
  have hr := e_440_5
  linear_combination hr

theorem publicBatchWrapper86_f5053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 27) = a (.wire 16 23) * a (.virt 2659) := by
  have c28284 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28285 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28286 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_6
  simp only [← c28284, ← c28285, ← c28286] at e_440_6
  have hr := e_440_6
  linear_combination hr

theorem publicBatchWrapper86_f5054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 31) = a (.wire 16 23) * a (.virt 2660) := by
  have c28287 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28288 := (publicBatchWrapper86_copies884 a h).1
  have c28289 := (publicBatchWrapper86_copies884 a h).2.1
  have e_440_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_7
  simp only [← c28287, ← c28288, ← c28289] at e_440_7
  have hr := e_440_7
  linear_combination hr

theorem publicBatchWrapper86_f5055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 35) = a (.wire 16 23) * a (.virt 2661) := by
  have c28290 := (publicBatchWrapper86_copies884 a h).2.2.1
  have c28291 := (publicBatchWrapper86_copies884 a h).2.2.2.1
  have c28292 := (publicBatchWrapper86_copies884 a h).2.2.2.2.1
  have e_440_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_8
  simp only [← c28290, ← c28291, ← c28292] at e_440_8
  have hr := e_440_8
  linear_combination hr

theorem publicBatchWrapper86_f5056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 39) = a (.wire 16 23) * a (.virt 2662) := by
  have c28293 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.1
  have c28294 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.1
  have c28295 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.1
  have e_440_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_9
  simp only [← c28293, ← c28294, ← c28295] at e_440_9
  have hr := e_440_9
  linear_combination hr

theorem publicBatchWrapper86_f5057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 43) = a (.wire 16 23) * a (.virt 2663) := by
  have c28296 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.1
  have c28297 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.1
  have c28298 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_440_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_10
  simp only [← c28296, ← c28297, ← c28298] at e_440_10
  have hr := e_440_10
  linear_combination hr

theorem publicBatchWrapper86_f5058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 47) = a (.wire 16 23) * a (.virt 2664) := by
  have c28299 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28300 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28301 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_11
  simp only [← c28299, ← c28300, ← c28301] at e_440_11
  have hr := e_440_11
  linear_combination hr

theorem publicBatchWrapper86_f5059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 51) = a (.wire 16 23) * a (.virt 2665) := by
  have c28302 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28303 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28304 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_12
  simp only [← c28302, ← c28303, ← c28304] at e_440_12
  have hr := e_440_12
  linear_combination hr

theorem publicBatchWrapper86_f5060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 55) = a (.wire 16 23) * a (.virt 2666) := by
  have c28305 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28306 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28307 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_13
  simp only [← c28305, ← c28306, ← c28307] at e_440_13
  have hr := e_440_13
  linear_combination hr

theorem publicBatchWrapper86_f5061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 59) = a (.wire 16 23) * a (.virt 2667) := by
  have c28308 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28309 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28310 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_14
  simp only [← c28308, ← c28309, ← c28310] at e_440_14
  have hr := e_440_14
  linear_combination hr

theorem publicBatchWrapper86_f5062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 63) = a (.wire 16 23) * a (.virt 2668) := by
  have c28311 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28312 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28313 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_15
  simp only [← c28311, ← c28312, ← c28313] at e_440_15
  have hr := e_440_15
  linear_combination hr

theorem publicBatchWrapper86_f5063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 67) = a (.wire 16 23) * a (.virt 2669) := by
  have c28314 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28315 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28316 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_16
  simp only [← c28314, ← c28315, ← c28316] at e_440_16
  have hr := e_440_16
  linear_combination hr

theorem publicBatchWrapper86_f5064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 71) = a (.wire 16 23) * a (.virt 2670) := by
  have c28317 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28318 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28319 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_440_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_17
  simp only [← c28317, ← c28318, ← c28319] at e_440_17
  have hr := e_440_17
  linear_combination hr

theorem publicBatchWrapper86_f5065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 75) = a (.wire 16 23) * a (.virt 2671) := by
  have c28320 := (publicBatchWrapper86_copies885 a h).1
  have c28321 := (publicBatchWrapper86_copies885 a h).2.1
  have c28322 := (publicBatchWrapper86_copies885 a h).2.2.1
  have e_440_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_18
  simp only [← c28320, ← c28321, ← c28322] at e_440_18
  have hr := e_440_18
  linear_combination hr

theorem publicBatchWrapper86_f5066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 79) = a (.wire 16 23) * a (.virt 2672) := by
  have c28323 := (publicBatchWrapper86_copies885 a h).2.2.2.1
  have c28324 := (publicBatchWrapper86_copies885 a h).2.2.2.2.1
  have c28325 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.1
  have e_440_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_19
  simp only [← c28323, ← c28324, ← c28325] at e_440_19
  have hr := e_440_19
  linear_combination hr

theorem publicBatchWrapper86_f5067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 3) = a (.wire 16 23) * a (.virt 2673) := by
  have c28326 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.1
  have c28327 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.1
  have c28328 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.1
  have e_441_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_0
  simp only [← c28326, ← c28327, ← c28328] at e_441_0
  have hr := e_441_0
  linear_combination hr

theorem publicBatchWrapper86_f5068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 7) = a (.wire 16 23) * a (.virt 2674) := by
  have c28329 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.1
  have c28330 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28331 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_1
  simp only [← c28329, ← c28330, ← c28331] at e_441_1
  have hr := e_441_1
  linear_combination hr

theorem publicBatchWrapper86_f5069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 11) = a (.wire 16 23) * a (.virt 2675) := by
  have c28332 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28333 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28334 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_2
  simp only [← c28332, ← c28333, ← c28334] at e_441_2
  have hr := e_441_2
  linear_combination hr

theorem publicBatchWrapper86_f5070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 15) = a (.wire 16 23) * a (.virt 2676) := by
  have c28335 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28336 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28337 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_3
  simp only [← c28335, ← c28336, ← c28337] at e_441_3
  have hr := e_441_3
  linear_combination hr

theorem publicBatchWrapper86_f5071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 19) = a (.wire 16 23) * a (.virt 2677) := by
  have c28338 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28339 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28340 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_4
  simp only [← c28338, ← c28339, ← c28340] at e_441_4
  have hr := e_441_4
  linear_combination hr

theorem publicBatchWrapper86_f5072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 23) = a (.wire 16 23) * a (.virt 2678) := by
  have c28341 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28342 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28343 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_5
  simp only [← c28341, ← c28342, ← c28343] at e_441_5
  have hr := e_441_5
  linear_combination hr

theorem publicBatchWrapper86_f5073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 27) = a (.wire 16 23) * a (.virt 2679) := by
  have c28344 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28345 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28346 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_6
  simp only [← c28344, ← c28345, ← c28346] at e_441_6
  have hr := e_441_6
  linear_combination hr

theorem publicBatchWrapper86_f5074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 31) = a (.wire 16 23) * a (.virt 2680) := by
  have c28347 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28348 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28349 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_7
  simp only [← c28347, ← c28348, ← c28349] at e_441_7
  have hr := e_441_7
  linear_combination hr

theorem publicBatchWrapper86_f5075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 35) = a (.wire 16 23) * a (.virt 2681) := by
  have c28350 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28351 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28352 := (publicBatchWrapper86_copies886 a h).1
  have e_441_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_8
  simp only [← c28350, ← c28351, ← c28352] at e_441_8
  have hr := e_441_8
  linear_combination hr

theorem publicBatchWrapper86_f5076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 39) = a (.wire 16 23) * a (.virt 2682) := by
  have c28353 := (publicBatchWrapper86_copies886 a h).2.1
  have c28354 := (publicBatchWrapper86_copies886 a h).2.2.1
  have c28355 := (publicBatchWrapper86_copies886 a h).2.2.2.1
  have e_441_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_9
  simp only [← c28353, ← c28354, ← c28355] at e_441_9
  have hr := e_441_9
  linear_combination hr

theorem publicBatchWrapper86_f5077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 43) = a (.wire 16 23) * a (.virt 2683) := by
  have c28356 := (publicBatchWrapper86_copies886 a h).2.2.2.2.1
  have c28357 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.1
  have c28358 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.1
  have e_441_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_10
  simp only [← c28356, ← c28357, ← c28358] at e_441_10
  have hr := e_441_10
  linear_combination hr

theorem publicBatchWrapper86_f5078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 47) = a (.wire 16 23) * a (.virt 2684) := by
  have c28359 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.1
  have c28360 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.1
  have c28361 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.1
  have e_441_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_11
  simp only [← c28359, ← c28360, ← c28361] at e_441_11
  have hr := e_441_11
  linear_combination hr

theorem publicBatchWrapper86_f5079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 51) = a (.wire 16 23) * a (.virt 2685) := by
  have c28362 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28363 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28364 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_12
  simp only [← c28362, ← c28363, ← c28364] at e_441_12
  have hr := e_441_12
  linear_combination hr

theorem publicBatchWrapper86_f5080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 55) = a (.wire 16 23) * a (.virt 2686) := by
  have c28365 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28366 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28367 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_13
  simp only [← c28365, ← c28366, ← c28367] at e_441_13
  have hr := e_441_13
  linear_combination hr

theorem publicBatchWrapper86_f5081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 59) = a (.wire 16 23) * a (.virt 2687) := by
  have c28368 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28369 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28370 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_14
  simp only [← c28368, ← c28369, ← c28370] at e_441_14
  have hr := e_441_14
  linear_combination hr

theorem publicBatchWrapper86_f5082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 63) = a (.wire 16 23) * a (.virt 2688) := by
  have c28371 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28372 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28373 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_15
  simp only [← c28371, ← c28372, ← c28373] at e_441_15
  have hr := e_441_15
  linear_combination hr

theorem publicBatchWrapper86_f5083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 67) = a (.wire 16 23) * a (.virt 2689) := by
  have c28374 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28375 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28376 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_16
  simp only [← c28374, ← c28375, ← c28376] at e_441_16
  have hr := e_441_16
  linear_combination hr

theorem publicBatchWrapper86_f5084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 71) = a (.wire 16 23) * a (.virt 2690) := by
  have c28377 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28378 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28379 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_17
  simp only [← c28377, ← c28378, ← c28379] at e_441_17
  have hr := e_441_17
  linear_combination hr

theorem publicBatchWrapper86_f5085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 75) = a (.wire 16 23) * a (.virt 2691) := by
  have c28380 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28381 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28382 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_18
  simp only [← c28380, ← c28381, ← c28382] at e_441_18
  have hr := e_441_18
  linear_combination hr

theorem publicBatchWrapper86_f5086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 79) = a (.wire 16 23) * a (.virt 2692) := by
  have c28383 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28384 := (publicBatchWrapper86_copies887 a h).1
  have c28385 := (publicBatchWrapper86_copies887 a h).2.1
  have e_441_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_19
  simp only [← c28383, ← c28384, ← c28385] at e_441_19
  have hr := e_441_19
  linear_combination hr

theorem publicBatchWrapper86_f5087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 3) = a (.wire 16 23) * a (.virt 2693) := by
  have c28386 := (publicBatchWrapper86_copies887 a h).2.2.1
  have c28387 := (publicBatchWrapper86_copies887 a h).2.2.2.1
  have c28388 := (publicBatchWrapper86_copies887 a h).2.2.2.2.1
  have e_442_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_0
  simp only [← c28386, ← c28387, ← c28388] at e_442_0
  have hr := e_442_0
  linear_combination hr

theorem publicBatchWrapper86_f5088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 7) = a (.wire 16 23) * a (.virt 2694) := by
  have c28389 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.1
  have c28390 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.1
  have c28391 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.1
  have e_442_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_1
  simp only [← c28389, ← c28390, ← c28391] at e_442_1
  have hr := e_442_1
  linear_combination hr

theorem publicBatchWrapper86_f5089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 11) = a (.wire 16 23) * a (.virt 2695) := by
  have c28392 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.1
  have c28393 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.1
  have c28394 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_442_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_2
  simp only [← c28392, ← c28393, ← c28394] at e_442_2
  have hr := e_442_2
  linear_combination hr

theorem publicBatchWrapper86_f5090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 15) = a (.wire 16 23) * a (.virt 2696) := by
  have c28395 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28396 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28397 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_3
  simp only [← c28395, ← c28396, ← c28397] at e_442_3
  have hr := e_442_3
  linear_combination hr

theorem publicBatchWrapper86_f5091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 19) = a (.wire 16 23) * a (.virt 2697) := by
  have c28398 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28399 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28400 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_4
  simp only [← c28398, ← c28399, ← c28400] at e_442_4
  have hr := e_442_4
  linear_combination hr

theorem publicBatchWrapper86_f5092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 23) = a (.wire 16 23) * a (.virt 2698) := by
  have c28401 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28402 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28403 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_5
  simp only [← c28401, ← c28402, ← c28403] at e_442_5
  have hr := e_442_5
  linear_combination hr

theorem publicBatchWrapper86_f5093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 27) = a (.wire 16 23) * a (.virt 2699) := by
  have c28404 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28405 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28406 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_6
  simp only [← c28404, ← c28405, ← c28406] at e_442_6
  have hr := e_442_6
  linear_combination hr

theorem publicBatchWrapper86_f5094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 31) = a (.wire 16 23) * a (.virt 2700) := by
  have c28407 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28408 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28409 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_7
  simp only [← c28407, ← c28408, ← c28409] at e_442_7
  have hr := e_442_7
  linear_combination hr

theorem publicBatchWrapper86_f5095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 35) = a (.wire 16 23) * a (.virt 2701) := by
  have c28410 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28411 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28412 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_8
  simp only [← c28410, ← c28411, ← c28412] at e_442_8
  have hr := e_442_8
  linear_combination hr

theorem publicBatchWrapper86_f5096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 39) = a (.wire 16 23) * a (.virt 2702) := by
  have c28413 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28414 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28415 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_442_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_9
  simp only [← c28413, ← c28414, ← c28415] at e_442_9
  have hr := e_442_9
  linear_combination hr

theorem publicBatchWrapper86_f5097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 43) = a (.wire 16 23) * a (.virt 2703) := by
  have c28416 := (publicBatchWrapper86_copies888 a h).1
  have c28417 := (publicBatchWrapper86_copies888 a h).2.1
  have c28418 := (publicBatchWrapper86_copies888 a h).2.2.1
  have e_442_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_10
  simp only [← c28416, ← c28417, ← c28418] at e_442_10
  have hr := e_442_10
  linear_combination hr

theorem publicBatchWrapper86_f5098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 47) = a (.wire 16 23) * a (.virt 2704) := by
  have c28419 := (publicBatchWrapper86_copies888 a h).2.2.2.1
  have c28420 := (publicBatchWrapper86_copies888 a h).2.2.2.2.1
  have c28421 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.1
  have e_442_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_11
  simp only [← c28419, ← c28420, ← c28421] at e_442_11
  have hr := e_442_11
  linear_combination hr

theorem publicBatchWrapper86_f5099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 51) = a (.wire 16 23) * a (.virt 2705) := by
  have c28422 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.1
  have c28423 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.1
  have c28424 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.1
  have e_442_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_12
  simp only [← c28422, ← c28423, ← c28424] at e_442_12
  have hr := e_442_12
  linear_combination hr

theorem publicBatchWrapper86_f5100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 55) = a (.wire 16 23) * a (.virt 2706) := by
  have c28425 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.1
  have c28426 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28427 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_13
  simp only [← c28425, ← c28426, ← c28427] at e_442_13
  have hr := e_442_13
  linear_combination hr

theorem publicBatchWrapper86_f5101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 59) = a (.wire 16 23) * a (.virt 2707) := by
  have c28428 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28429 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28430 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_14
  simp only [← c28428, ← c28429, ← c28430] at e_442_14
  have hr := e_442_14
  linear_combination hr

theorem publicBatchWrapper86_f5102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 63) = a (.wire 16 23) * a (.virt 2708) := by
  have c28431 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28432 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28433 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_15
  simp only [← c28431, ← c28432, ← c28433] at e_442_15
  have hr := e_442_15
  linear_combination hr

theorem publicBatchWrapper86_f5103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 67) = a (.wire 16 23) * a (.virt 2709) := by
  have c28434 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28435 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28436 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_16
  simp only [← c28434, ← c28435, ← c28436] at e_442_16
  have hr := e_442_16
  linear_combination hr

theorem publicBatchWrapper86_f5104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 71) = a (.wire 16 23) * a (.virt 2710) := by
  have c28437 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28438 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28439 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_17
  simp only [← c28437, ← c28438, ← c28439] at e_442_17
  have hr := e_442_17
  linear_combination hr

theorem publicBatchWrapper86_f5105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 75) = a (.wire 16 23) * a (.virt 2711) := by
  have c28440 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28441 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28442 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_18
  simp only [← c28440, ← c28441, ← c28442] at e_442_18
  have hr := e_442_18
  linear_combination hr

theorem publicBatchWrapper86_f5106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 79) = a (.wire 16 23) * a (.virt 2712) := by
  have c28443 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28444 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28445 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_19
  simp only [← c28443, ← c28444, ← c28445] at e_442_19
  have hr := e_442_19
  linear_combination hr

theorem publicBatchWrapper86_f5107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 3) = a (.wire 16 23) * a (.virt 2713) := by
  have c28446 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28447 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28448 := (publicBatchWrapper86_copies889 a h).1
  have e_443_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_0
  simp only [← c28446, ← c28447, ← c28448] at e_443_0
  have hr := e_443_0
  linear_combination hr

theorem publicBatchWrapper86_f5108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 7) = a (.wire 16 23) * a (.virt 2714) := by
  have c28449 := (publicBatchWrapper86_copies889 a h).2.1
  have c28450 := (publicBatchWrapper86_copies889 a h).2.2.1
  have c28451 := (publicBatchWrapper86_copies889 a h).2.2.2.1
  have e_443_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_1
  simp only [← c28449, ← c28450, ← c28451] at e_443_1
  have hr := e_443_1
  linear_combination hr

theorem publicBatchWrapper86_f5109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 11) = a (.wire 16 23) * a (.virt 2715) := by
  have c28452 := (publicBatchWrapper86_copies889 a h).2.2.2.2.1
  have c28453 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.1
  have c28454 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.1
  have e_443_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_2
  simp only [← c28452, ← c28453, ← c28454] at e_443_2
  have hr := e_443_2
  linear_combination hr

theorem publicBatchWrapper86_f5110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 15) = a (.wire 16 23) * a (.virt 2716) := by
  have c28455 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.1
  have c28456 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.1
  have c28457 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.1
  have e_443_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_3
  simp only [← c28455, ← c28456, ← c28457] at e_443_3
  have hr := e_443_3
  linear_combination hr

theorem publicBatchWrapper86_f5111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 19) = a (.wire 16 23) * a (.virt 2717) := by
  have c28458 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28459 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28460 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_4
  simp only [← c28458, ← c28459, ← c28460] at e_443_4
  have hr := e_443_4
  linear_combination hr

theorem publicBatchWrapper86_f5112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 23) = a (.wire 16 23) * a (.virt 2718) := by
  have c28461 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28462 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28463 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_5
  simp only [← c28461, ← c28462, ← c28463] at e_443_5
  have hr := e_443_5
  linear_combination hr

theorem publicBatchWrapper86_f5113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 27) = a (.wire 16 23) * a (.virt 2719) := by
  have c28464 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28465 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28466 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_6
  simp only [← c28464, ← c28465, ← c28466] at e_443_6
  have hr := e_443_6
  linear_combination hr

theorem publicBatchWrapper86_f5114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 31) = a (.wire 16 23) * a (.virt 2720) := by
  have c28467 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28468 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28469 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_7
  simp only [← c28467, ← c28468, ← c28469] at e_443_7
  have hr := e_443_7
  linear_combination hr

theorem publicBatchWrapper86_f5115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 35) = a (.wire 16 23) * a (.virt 2721) := by
  have c28470 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28471 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28472 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_8
  simp only [← c28470, ← c28471, ← c28472] at e_443_8
  have hr := e_443_8
  linear_combination hr

theorem publicBatchWrapper86_f5116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 39) = a (.wire 16 23) * a (.virt 2722) := by
  have c28473 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28474 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28475 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_9
  simp only [← c28473, ← c28474, ← c28475] at e_443_9
  have hr := e_443_9
  linear_combination hr

theorem publicBatchWrapper86_f5117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 43) = a (.wire 16 23) * a (.virt 2723) := by
  have c28476 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28477 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28478 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_10
  simp only [← c28476, ← c28477, ← c28478] at e_443_10
  have hr := e_443_10
  linear_combination hr

theorem publicBatchWrapper86_f5118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 47) = a (.wire 16 23) * a (.virt 2724) := by
  have c28479 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28480 := (publicBatchWrapper86_copies890 a h).1
  have c28481 := (publicBatchWrapper86_copies890 a h).2.1
  have e_443_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_11
  simp only [← c28479, ← c28480, ← c28481] at e_443_11
  have hr := e_443_11
  linear_combination hr

theorem publicBatchWrapper86_f5119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 51) = a (.wire 16 23) * a (.virt 2725) := by
  have c28482 := (publicBatchWrapper86_copies890 a h).2.2.1
  have c28483 := (publicBatchWrapper86_copies890 a h).2.2.2.1
  have c28484 := (publicBatchWrapper86_copies890 a h).2.2.2.2.1
  have e_443_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_12
  simp only [← c28482, ← c28483, ← c28484] at e_443_12
  have hr := e_443_12
  linear_combination hr

theorem publicBatchWrapper86_f5120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 55) = a (.wire 16 23) * a (.virt 2726) := by
  have c28485 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.1
  have c28486 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.1
  have c28487 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.1
  have e_443_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_13
  simp only [← c28485, ← c28486, ← c28487] at e_443_13
  have hr := e_443_13
  linear_combination hr

theorem publicBatchWrapper86_f5121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 59) = a (.wire 16 23) * a (.virt 2727) := by
  have c28488 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.1
  have c28489 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.1
  have c28490 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_443_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_14
  simp only [← c28488, ← c28489, ← c28490] at e_443_14
  have hr := e_443_14
  linear_combination hr

theorem publicBatchWrapper86_f5122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 63) = a (.wire 16 23) * a (.virt 2728) := by
  have c28491 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28492 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28493 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_15
  simp only [← c28491, ← c28492, ← c28493] at e_443_15
  have hr := e_443_15
  linear_combination hr

theorem publicBatchWrapper86_f5123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 67) = a (.wire 16 23) * a (.virt 2729) := by
  have c28494 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28495 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28496 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_16
  simp only [← c28494, ← c28495, ← c28496] at e_443_16
  have hr := e_443_16
  linear_combination hr

theorem publicBatchWrapper86_f5124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 71) = a (.wire 16 23) * a (.virt 2730) := by
  have c28497 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28498 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28499 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_17
  simp only [← c28497, ← c28498, ← c28499] at e_443_17
  have hr := e_443_17
  linear_combination hr

theorem publicBatchWrapper86_f5125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 75) = a (.wire 16 23) * a (.virt 2731) := by
  have c28500 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28501 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28502 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_18
  simp only [← c28500, ← c28501, ← c28502] at e_443_18
  have hr := e_443_18
  linear_combination hr

theorem publicBatchWrapper86_f5126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 79) = a (.wire 16 23) * a (.virt 2732) := by
  have c28503 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28504 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28505 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_19
  simp only [← c28503, ← c28504, ← c28505] at e_443_19
  have hr := e_443_19
  linear_combination hr

theorem publicBatchWrapper86_f5127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 3) = a (.wire 16 23) * a (.virt 2733) := by
  have c28506 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28507 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28508 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_0
  simp only [← c28506, ← c28507, ← c28508] at e_444_0
  have hr := e_444_0
  linear_combination hr

theorem publicBatchWrapper86_f5128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 7) = a (.wire 16 23) * a (.virt 2734) := by
  have c28509 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28510 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28511 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_444_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_1
  simp only [← c28509, ← c28510, ← c28511] at e_444_1
  have hr := e_444_1
  linear_combination hr

theorem publicBatchWrapper86_f5129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 11) = a (.wire 16 23) * a (.virt 2735) := by
  have c28512 := (publicBatchWrapper86_copies891 a h).1
  have c28513 := (publicBatchWrapper86_copies891 a h).2.1
  have c28514 := (publicBatchWrapper86_copies891 a h).2.2.1
  have e_444_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_2
  simp only [← c28512, ← c28513, ← c28514] at e_444_2
  have hr := e_444_2
  linear_combination hr

theorem publicBatchWrapper86_f5130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 15) = a (.wire 16 23) * a (.virt 2736) := by
  have c28515 := (publicBatchWrapper86_copies891 a h).2.2.2.1
  have c28516 := (publicBatchWrapper86_copies891 a h).2.2.2.2.1
  have c28517 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.1
  have e_444_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_3
  simp only [← c28515, ← c28516, ← c28517] at e_444_3
  have hr := e_444_3
  linear_combination hr

theorem publicBatchWrapper86_f5131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 19) = a (.wire 16 23) * a (.virt 2737) := by
  have c28518 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.1
  have c28519 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.1
  have c28520 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.1
  have e_444_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_4
  simp only [← c28518, ← c28519, ← c28520] at e_444_4
  have hr := e_444_4
  linear_combination hr

theorem publicBatchWrapper86_f5132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 23) = a (.wire 16 23) * a (.virt 2738) := by
  have c28521 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.1
  have c28522 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28523 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_5
  simp only [← c28521, ← c28522, ← c28523] at e_444_5
  have hr := e_444_5
  linear_combination hr

theorem publicBatchWrapper86_f5133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 27) = a (.wire 16 23) * a (.virt 2739) := by
  have c28524 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28525 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28526 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_6
  simp only [← c28524, ← c28525, ← c28526] at e_444_6
  have hr := e_444_6
  linear_combination hr

theorem publicBatchWrapper86_f5134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 31) = a (.wire 16 23) * a (.virt 2740) := by
  have c28527 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28528 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28529 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_7
  simp only [← c28527, ← c28528, ← c28529] at e_444_7
  have hr := e_444_7
  linear_combination hr

theorem publicBatchWrapper86_f5135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 35) = a (.wire 16 23) * a (.virt 2741) := by
  have c28530 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28531 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28532 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_8
  simp only [← c28530, ← c28531, ← c28532] at e_444_8
  have hr := e_444_8
  linear_combination hr

theorem publicBatchWrapper86_f5136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 39) = a (.wire 16 23) * a (.virt 2742) := by
  have c28533 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28534 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28535 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_9
  simp only [← c28533, ← c28534, ← c28535] at e_444_9
  have hr := e_444_9
  linear_combination hr

theorem publicBatchWrapper86_f5137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 43) = a (.wire 16 23) * a (.virt 2743) := by
  have c28536 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28537 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28538 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_10
  simp only [← c28536, ← c28537, ← c28538] at e_444_10
  have hr := e_444_10
  linear_combination hr

theorem publicBatchWrapper86_f5138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 47) = a (.wire 16 23) * a (.virt 2744) := by
  have c28539 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28540 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28541 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_11
  simp only [← c28539, ← c28540, ← c28541] at e_444_11
  have hr := e_444_11
  linear_combination hr

theorem publicBatchWrapper86_f5139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 51) = a (.wire 16 23) * a (.virt 2745) := by
  have c28542 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28543 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28544 := (publicBatchWrapper86_copies892 a h).1
  have e_444_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_12
  simp only [← c28542, ← c28543, ← c28544] at e_444_12
  have hr := e_444_12
  linear_combination hr

theorem publicBatchWrapper86_f5140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 55) = a (.wire 16 23) * a (.virt 2746) := by
  have c28545 := (publicBatchWrapper86_copies892 a h).2.1
  have c28546 := (publicBatchWrapper86_copies892 a h).2.2.1
  have c28547 := (publicBatchWrapper86_copies892 a h).2.2.2.1
  have e_444_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_13
  simp only [← c28545, ← c28546, ← c28547] at e_444_13
  have hr := e_444_13
  linear_combination hr

theorem publicBatchWrapper86_f5141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 59) = a (.wire 16 23) * a (.virt 2747) := by
  have c28548 := (publicBatchWrapper86_copies892 a h).2.2.2.2.1
  have c28549 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.1
  have c28550 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.1
  have e_444_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_14
  simp only [← c28548, ← c28549, ← c28550] at e_444_14
  have hr := e_444_14
  linear_combination hr

theorem publicBatchWrapper86_f5142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 63) = a (.wire 16 23) * a (.virt 2748) := by
  have c28551 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.1
  have c28552 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.1
  have c28553 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.1
  have e_444_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_15
  simp only [← c28551, ← c28552, ← c28553] at e_444_15
  have hr := e_444_15
  linear_combination hr

theorem publicBatchWrapper86_f5143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 67) = a (.wire 16 23) * a (.virt 2749) := by
  have c28554 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28555 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28556 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_16
  simp only [← c28554, ← c28555, ← c28556] at e_444_16
  have hr := e_444_16
  linear_combination hr

theorem publicBatchWrapper86_f5144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 71) = a (.wire 16 23) * a (.virt 2750) := by
  have c28557 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28558 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28559 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_17
  simp only [← c28557, ← c28558, ← c28559] at e_444_17
  have hr := e_444_17
  linear_combination hr

theorem publicBatchWrapper86_f5145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 75) = a (.wire 16 23) * a (.virt 2751) := by
  have c28560 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28561 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28562 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_18
  simp only [← c28560, ← c28561, ← c28562] at e_444_18
  have hr := e_444_18
  linear_combination hr

theorem publicBatchWrapper86_f5146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 79) = a (.wire 16 23) * a (.virt 2752) := by
  have c28563 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28564 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28565 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_19
  simp only [← c28563, ← c28564, ← c28565] at e_444_19
  have hr := e_444_19
  linear_combination hr

theorem publicBatchWrapper86_f5147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 3) = a (.wire 16 23) * a (.virt 2753) := by
  have c28566 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28567 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28568 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_0
  simp only [← c28566, ← c28567, ← c28568] at e_445_0
  have hr := e_445_0
  linear_combination hr

theorem publicBatchWrapper86_f5148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 7) = a (.wire 16 23) * a (.virt 2754) := by
  have c28569 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28570 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28571 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_1
  simp only [← c28569, ← c28570, ← c28571] at e_445_1
  have hr := e_445_1
  linear_combination hr

theorem publicBatchWrapper86_f5149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 11) = a (.wire 16 23) * a (.virt 2755) := by
  have c28572 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28573 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28574 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_2
  simp only [← c28572, ← c28573, ← c28574] at e_445_2
  have hr := e_445_2
  linear_combination hr

theorem publicBatchWrapper86_f5150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 15) = a (.wire 16 23) * a (.virt 2756) := by
  have c28575 := (publicBatchWrapper86_copies892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28576 := (publicBatchWrapper86_copies893 a h).1
  have c28577 := (publicBatchWrapper86_copies893 a h).2.1
  have e_445_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_3
  simp only [← c28575, ← c28576, ← c28577] at e_445_3
  have hr := e_445_3
  linear_combination hr

theorem publicBatchWrapper86_f5151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 19) = a (.wire 16 23) * a (.virt 2757) := by
  have c28578 := (publicBatchWrapper86_copies893 a h).2.2.1
  have c28579 := (publicBatchWrapper86_copies893 a h).2.2.2.1
  have c28580 := (publicBatchWrapper86_copies893 a h).2.2.2.2.1
  have e_445_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_4
  simp only [← c28578, ← c28579, ← c28580] at e_445_4
  have hr := e_445_4
  linear_combination hr

theorem publicBatchWrapper86_f5152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 23) = a (.wire 16 23) * a (.virt 2758) := by
  have c28581 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.1
  have c28582 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.1
  have c28583 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.1
  have e_445_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_5
  simp only [← c28581, ← c28582, ← c28583] at e_445_5
  have hr := e_445_5
  linear_combination hr

theorem publicBatchWrapper86_f5153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 27) = a (.wire 16 23) * a (.virt 2759) := by
  have c28584 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.1
  have c28585 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.1
  have c28586 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_445_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_6
  simp only [← c28584, ← c28585, ← c28586] at e_445_6
  have hr := e_445_6
  linear_combination hr

theorem publicBatchWrapper86_f5154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 31) = a (.wire 16 23) * a (.virt 2760) := by
  have c28587 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28588 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28589 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_7
  simp only [← c28587, ← c28588, ← c28589] at e_445_7
  have hr := e_445_7
  linear_combination hr

theorem publicBatchWrapper86_f5155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 35) = a (.wire 16 23) * a (.virt 2761) := by
  have c28590 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28591 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28592 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_8
  simp only [← c28590, ← c28591, ← c28592] at e_445_8
  have hr := e_445_8
  linear_combination hr

theorem publicBatchWrapper86_f5156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 39) = a (.wire 16 23) * a (.virt 2762) := by
  have c28593 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28594 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28595 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_9
  simp only [← c28593, ← c28594, ← c28595] at e_445_9
  have hr := e_445_9
  linear_combination hr

theorem publicBatchWrapper86_f5157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 43) = a (.wire 16 23) * a (.virt 2763) := by
  have c28596 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28597 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28598 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_10
  simp only [← c28596, ← c28597, ← c28598] at e_445_10
  have hr := e_445_10
  linear_combination hr

theorem publicBatchWrapper86_f5158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 47) = a (.wire 16 23) * a (.virt 2764) := by
  have c28599 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28600 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28601 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_11
  simp only [← c28599, ← c28600, ← c28601] at e_445_11
  have hr := e_445_11
  linear_combination hr

theorem publicBatchWrapper86_f5159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 51) = a (.wire 16 23) * a (.virt 2765) := by
  have c28602 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28603 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28604 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_12
  simp only [← c28602, ← c28603, ← c28604] at e_445_12
  have hr := e_445_12
  linear_combination hr

theorem publicBatchWrapper86_f5160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 55) = a (.wire 16 23) * a (.virt 2766) := by
  have c28605 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28606 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28607 := (publicBatchWrapper86_copies893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_445_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_13
  simp only [← c28605, ← c28606, ← c28607] at e_445_13
  have hr := e_445_13
  linear_combination hr

theorem publicBatchWrapper86_f5161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 59) = a (.wire 16 23) * a (.virt 2767) := by
  have c28608 := (publicBatchWrapper86_copies894 a h).1
  have c28609 := (publicBatchWrapper86_copies894 a h).2.1
  have c28610 := (publicBatchWrapper86_copies894 a h).2.2.1
  have e_445_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_14
  simp only [← c28608, ← c28609, ← c28610] at e_445_14
  have hr := e_445_14
  linear_combination hr

theorem publicBatchWrapper86_f5162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 63) = a (.wire 16 23) * a (.virt 2768) := by
  have c28611 := (publicBatchWrapper86_copies894 a h).2.2.2.1
  have c28612 := (publicBatchWrapper86_copies894 a h).2.2.2.2.1
  have c28613 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.1
  have e_445_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_15
  simp only [← c28611, ← c28612, ← c28613] at e_445_15
  have hr := e_445_15
  linear_combination hr

theorem publicBatchWrapper86_f5163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 67) = a (.wire 16 23) * a (.virt 2769) := by
  have c28614 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.1
  have c28615 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.1
  have c28616 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.1
  have e_445_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_16
  simp only [← c28614, ← c28615, ← c28616] at e_445_16
  have hr := e_445_16
  linear_combination hr

theorem publicBatchWrapper86_f5164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 71) = a (.wire 16 59) * a (.virt 2810) := by
  have c28617 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.1
  have c28618 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28619 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_17
  simp only [← c28617, ← c28618, ← c28619] at e_445_17
  have hr := e_445_17
  linear_combination hr

theorem publicBatchWrapper86_f5165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 75) = a (.wire 16 59) * a (.virt 2811) := by
  have c28620 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28621 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28622 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_18
  simp only [← c28620, ← c28621, ← c28622] at e_445_18
  have hr := e_445_18
  linear_combination hr

theorem publicBatchWrapper86_f5166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 79) = a (.wire 16 59) * a (.virt 2812) := by
  have c28623 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28624 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28625 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_19
  simp only [← c28623, ← c28624, ← c28625] at e_445_19
  have hr := e_445_19
  linear_combination hr

theorem publicBatchWrapper86_f5167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 3) = a (.wire 16 59) * a (.virt 2813) := by
  have c28626 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28627 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28628 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_0
  simp only [← c28626, ← c28627, ← c28628] at e_446_0
  have hr := e_446_0
  linear_combination hr

theorem publicBatchWrapper86_f5168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 7) = a (.wire 16 59) * a (.virt 2814) := by
  have c28629 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28630 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28631 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_1
  simp only [← c28629, ← c28630, ← c28631] at e_446_1
  have hr := e_446_1
  linear_combination hr

theorem publicBatchWrapper86_f5169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 11) = a (.wire 16 59) * a (.virt 2815) := by
  have c28632 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28633 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28634 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_2
  simp only [← c28632, ← c28633, ← c28634] at e_446_2
  have hr := e_446_2
  linear_combination hr

theorem publicBatchWrapper86_f5170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 15) = a (.wire 16 59) * a (.virt 2816) := by
  have c28635 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28636 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28637 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_3
  simp only [← c28635, ← c28636, ← c28637] at e_446_3
  have hr := e_446_3
  linear_combination hr

theorem publicBatchWrapper86_f5171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 19) = a (.wire 16 59) * a (.virt 2817) := by
  have c28638 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28639 := (publicBatchWrapper86_copies894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28640 := (publicBatchWrapper86_copies895 a h).1
  have e_446_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_4
  simp only [← c28638, ← c28639, ← c28640] at e_446_4
  have hr := e_446_4
  linear_combination hr

theorem publicBatchWrapper86_f5172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 23) = a (.wire 16 59) * a (.virt 2818) := by
  have c28641 := (publicBatchWrapper86_copies895 a h).2.1
  have c28642 := (publicBatchWrapper86_copies895 a h).2.2.1
  have c28643 := (publicBatchWrapper86_copies895 a h).2.2.2.1
  have e_446_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_5
  simp only [← c28641, ← c28642, ← c28643] at e_446_5
  have hr := e_446_5
  linear_combination hr

theorem publicBatchWrapper86_f5173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 27) = a (.wire 16 59) * a (.virt 2819) := by
  have c28644 := (publicBatchWrapper86_copies895 a h).2.2.2.2.1
  have c28645 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.1
  have c28646 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.1
  have e_446_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_6
  simp only [← c28644, ← c28645, ← c28646] at e_446_6
  have hr := e_446_6
  linear_combination hr

theorem publicBatchWrapper86_f5174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 31) = a (.wire 16 59) * a (.virt 2820) := by
  have c28647 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.1
  have c28648 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.1
  have c28649 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.1
  have e_446_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_7
  simp only [← c28647, ← c28648, ← c28649] at e_446_7
  have hr := e_446_7
  linear_combination hr

theorem publicBatchWrapper86_f5175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 35) = a (.wire 16 59) * a (.virt 2821) := by
  have c28650 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28651 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28652 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_8
  simp only [← c28650, ← c28651, ← c28652] at e_446_8
  have hr := e_446_8
  linear_combination hr

theorem publicBatchWrapper86_f5176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 39) = a (.wire 16 59) * a (.virt 2822) := by
  have c28653 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28654 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28655 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_9
  simp only [← c28653, ← c28654, ← c28655] at e_446_9
  have hr := e_446_9
  linear_combination hr

theorem publicBatchWrapper86_f5177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 43) = a (.wire 16 59) * a (.virt 2823) := by
  have c28656 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28657 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28658 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_10
  simp only [← c28656, ← c28657, ← c28658] at e_446_10
  have hr := e_446_10
  linear_combination hr

theorem publicBatchWrapper86_f5178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 47) = a (.wire 16 59) * a (.virt 2824) := by
  have c28659 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28660 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28661 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_11
  simp only [← c28659, ← c28660, ← c28661] at e_446_11
  have hr := e_446_11
  linear_combination hr

theorem publicBatchWrapper86_f5179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 51) = a (.wire 16 59) * a (.virt 2825) := by
  have c28662 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28663 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28664 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_12
  simp only [← c28662, ← c28663, ← c28664] at e_446_12
  have hr := e_446_12
  linear_combination hr

theorem publicBatchWrapper86_f5180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 55) = a (.wire 16 59) * a (.virt 2826) := by
  have c28665 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28666 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28667 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_13
  simp only [← c28665, ← c28666, ← c28667] at e_446_13
  have hr := e_446_13
  linear_combination hr

theorem publicBatchWrapper86_f5181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 59) = a (.wire 16 59) * a (.virt 2827) := by
  have c28668 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28669 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28670 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_14
  simp only [← c28668, ← c28669, ← c28670] at e_446_14
  have hr := e_446_14
  linear_combination hr

theorem publicBatchWrapper86_f5182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 63) = a (.wire 16 59) * a (.virt 2828) := by
  have c28671 := (publicBatchWrapper86_copies895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28672 := (publicBatchWrapper86_copies896 a h).1
  have c28673 := (publicBatchWrapper86_copies896 a h).2.1
  have e_446_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_15
  simp only [← c28671, ← c28672, ← c28673] at e_446_15
  have hr := e_446_15
  linear_combination hr

theorem publicBatchWrapper86_f5183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 67) = a (.wire 16 59) * a (.virt 2829) := by
  have c28674 := (publicBatchWrapper86_copies896 a h).2.2.1
  have c28675 := (publicBatchWrapper86_copies896 a h).2.2.2.1
  have c28676 := (publicBatchWrapper86_copies896 a h).2.2.2.2.1
  have e_446_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_16
  simp only [← c28674, ← c28675, ← c28676] at e_446_16
  have hr := e_446_16
  linear_combination hr

theorem publicBatchWrapper86_f5184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 71) = a (.wire 16 59) * a (.virt 2830) := by
  have c28677 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.1
  have c28678 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.1
  have c28679 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.1
  have e_446_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_17
  simp only [← c28677, ← c28678, ← c28679] at e_446_17
  have hr := e_446_17
  linear_combination hr

theorem publicBatchWrapper86_f5185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 75) = a (.wire 16 59) * a (.virt 2831) := by
  have c28680 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.1
  have c28681 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.1
  have c28682 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_446_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_18
  simp only [← c28680, ← c28681, ← c28682] at e_446_18
  have hr := e_446_18
  linear_combination hr

theorem publicBatchWrapper86_f5186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 79) = a (.wire 16 59) * a (.virt 2832) := by
  have c28683 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28684 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28685 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_19
  simp only [← c28683, ← c28684, ← c28685] at e_446_19
  have hr := e_446_19
  linear_combination hr

theorem publicBatchWrapper86_f5187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 3) = a (.wire 16 59) * a (.virt 2833) := by
  have c28686 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28687 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28688 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_0
  simp only [← c28686, ← c28687, ← c28688] at e_447_0
  have hr := e_447_0
  linear_combination hr

theorem publicBatchWrapper86_f5188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 7) = a (.wire 16 59) * a (.virt 2834) := by
  have c28689 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28690 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28691 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_1
  simp only [← c28689, ← c28690, ← c28691] at e_447_1
  have hr := e_447_1
  linear_combination hr

theorem publicBatchWrapper86_f5189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 11) = a (.wire 16 59) * a (.virt 2835) := by
  have c28692 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28693 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28694 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_2
  simp only [← c28692, ← c28693, ← c28694] at e_447_2
  have hr := e_447_2
  linear_combination hr

theorem publicBatchWrapper86_f5190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 15) = a (.wire 16 59) * a (.virt 2836) := by
  have c28695 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28696 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28697 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_3
  simp only [← c28695, ← c28696, ← c28697] at e_447_3
  have hr := e_447_3
  linear_combination hr

theorem publicBatchWrapper86_f5191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 19) = a (.wire 16 59) * a (.virt 2837) := by
  have c28698 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28699 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28700 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_4
  simp only [← c28698, ← c28699, ← c28700] at e_447_4
  have hr := e_447_4
  linear_combination hr

theorem publicBatchWrapper86_f5192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 23) = a (.wire 16 59) * a (.virt 2838) := by
  have c28701 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28702 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28703 := (publicBatchWrapper86_copies896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_447_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_5
  simp only [← c28701, ← c28702, ← c28703] at e_447_5
  have hr := e_447_5
  linear_combination hr

theorem publicBatchWrapper86_f5193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 27) = a (.wire 16 59) * a (.virt 2839) := by
  have c28704 := (publicBatchWrapper86_copies897 a h).1
  have c28705 := (publicBatchWrapper86_copies897 a h).2.1
  have c28706 := (publicBatchWrapper86_copies897 a h).2.2.1
  have e_447_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_6
  simp only [← c28704, ← c28705, ← c28706] at e_447_6
  have hr := e_447_6
  linear_combination hr

theorem publicBatchWrapper86_f5194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 31) = a (.wire 16 59) * a (.virt 2840) := by
  have c28707 := (publicBatchWrapper86_copies897 a h).2.2.2.1
  have c28708 := (publicBatchWrapper86_copies897 a h).2.2.2.2.1
  have c28709 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.1
  have e_447_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_7
  simp only [← c28707, ← c28708, ← c28709] at e_447_7
  have hr := e_447_7
  linear_combination hr

theorem publicBatchWrapper86_f5195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 35) = a (.wire 16 59) * a (.virt 2841) := by
  have c28710 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.1
  have c28711 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.1
  have c28712 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.1
  have e_447_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_8
  simp only [← c28710, ← c28711, ← c28712] at e_447_8
  have hr := e_447_8
  linear_combination hr

theorem publicBatchWrapper86_f5196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 39) = a (.wire 16 59) * a (.virt 2842) := by
  have c28713 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.1
  have c28714 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28715 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_9
  simp only [← c28713, ← c28714, ← c28715] at e_447_9
  have hr := e_447_9
  linear_combination hr

theorem publicBatchWrapper86_f5197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 43) = a (.wire 16 59) * a (.virt 2843) := by
  have c28716 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28717 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28718 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_10
  simp only [← c28716, ← c28717, ← c28718] at e_447_10
  have hr := e_447_10
  linear_combination hr

theorem publicBatchWrapper86_f5198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 47) = a (.wire 16 59) * a (.virt 2844) := by
  have c28719 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28720 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28721 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_11
  simp only [← c28719, ← c28720, ← c28721] at e_447_11
  have hr := e_447_11
  linear_combination hr

theorem publicBatchWrapper86_f5199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 51) = a (.wire 16 59) * a (.virt 2845) := by
  have c28722 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28723 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28724 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_12
  simp only [← c28722, ← c28723, ← c28724] at e_447_12
  have hr := e_447_12
  linear_combination hr

theorem publicBatchWrapper86_f5200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 55) = a (.wire 16 59) * a (.virt 2846) := by
  have c28725 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28726 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28727 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_13
  simp only [← c28725, ← c28726, ← c28727] at e_447_13
  have hr := e_447_13
  linear_combination hr

theorem publicBatchWrapper86_f5201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 59) = a (.wire 16 59) * a (.virt 2847) := by
  have c28728 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28729 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28730 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_14
  simp only [← c28728, ← c28729, ← c28730] at e_447_14
  have hr := e_447_14
  linear_combination hr

theorem publicBatchWrapper86_f5202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 63) = a (.wire 16 59) * a (.virt 2848) := by
  have c28731 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28732 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28733 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_15
  simp only [← c28731, ← c28732, ← c28733] at e_447_15
  have hr := e_447_15
  linear_combination hr

theorem publicBatchWrapper86_f5203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 67) = a (.wire 16 59) * a (.virt 2849) := by
  have c28734 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28735 := (publicBatchWrapper86_copies897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28736 := (publicBatchWrapper86_copies898 a h).1
  have e_447_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_16
  simp only [← c28734, ← c28735, ← c28736] at e_447_16
  have hr := e_447_16
  linear_combination hr

theorem publicBatchWrapper86_f5204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 71) = a (.wire 16 59) * a (.virt 2850) := by
  have c28737 := (publicBatchWrapper86_copies898 a h).2.1
  have c28738 := (publicBatchWrapper86_copies898 a h).2.2.1
  have c28739 := (publicBatchWrapper86_copies898 a h).2.2.2.1
  have e_447_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_17
  simp only [← c28737, ← c28738, ← c28739] at e_447_17
  have hr := e_447_17
  linear_combination hr

theorem publicBatchWrapper86_f5205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 75) = a (.wire 16 59) * a (.virt 2851) := by
  have c28740 := (publicBatchWrapper86_copies898 a h).2.2.2.2.1
  have c28741 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.1
  have c28742 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.1
  have e_447_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_18
  simp only [← c28740, ← c28741, ← c28742] at e_447_18
  have hr := e_447_18
  linear_combination hr

theorem publicBatchWrapper86_f5206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 79) = a (.wire 16 59) * a (.virt 2852) := by
  have c28743 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.1
  have c28744 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.1
  have c28745 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.1
  have e_447_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_19
  simp only [← c28743, ← c28744, ← c28745] at e_447_19
  have hr := e_447_19
  linear_combination hr

theorem publicBatchWrapper86_f5207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 3) = a (.wire 16 59) * a (.virt 2853) := by
  have c28746 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28747 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28748 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_0
  simp only [← c28746, ← c28747, ← c28748] at e_448_0
  have hr := e_448_0
  linear_combination hr

theorem publicBatchWrapper86_f5208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 7) = a (.wire 16 59) * a (.virt 2854) := by
  have c28749 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28750 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28751 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_1
  simp only [← c28749, ← c28750, ← c28751] at e_448_1
  have hr := e_448_1
  linear_combination hr

theorem publicBatchWrapper86_f5209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 11) = a (.wire 16 59) * a (.virt 2855) := by
  have c28752 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28753 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28754 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_2
  simp only [← c28752, ← c28753, ← c28754] at e_448_2
  have hr := e_448_2
  linear_combination hr

theorem publicBatchWrapper86_f5210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 15) = a (.wire 16 59) * a (.virt 2856) := by
  have c28755 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28756 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28757 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_3
  simp only [← c28755, ← c28756, ← c28757] at e_448_3
  have hr := e_448_3
  linear_combination hr

theorem publicBatchWrapper86_f5211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 19) = a (.wire 16 59) * a (.virt 2857) := by
  have c28758 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28759 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28760 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_4
  simp only [← c28758, ← c28759, ← c28760] at e_448_4
  have hr := e_448_4
  linear_combination hr

theorem publicBatchWrapper86_f5212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 23) = a (.wire 16 59) * a (.virt 2858) := by
  have c28761 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28762 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28763 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_5
  simp only [← c28761, ← c28762, ← c28763] at e_448_5
  have hr := e_448_5
  linear_combination hr

theorem publicBatchWrapper86_f5213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 27) = a (.wire 16 59) * a (.virt 2859) := by
  have c28764 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28765 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28766 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_6
  simp only [← c28764, ← c28765, ← c28766] at e_448_6
  have hr := e_448_6
  linear_combination hr

theorem publicBatchWrapper86_f5214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 31) = a (.wire 16 59) * a (.virt 2860) := by
  have c28767 := (publicBatchWrapper86_copies898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28768 := (publicBatchWrapper86_copies899 a h).1
  have c28769 := (publicBatchWrapper86_copies899 a h).2.1
  have e_448_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_7
  simp only [← c28767, ← c28768, ← c28769] at e_448_7
  have hr := e_448_7
  linear_combination hr

theorem publicBatchWrapper86_f5215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 35) = a (.wire 16 59) * a (.virt 2861) := by
  have c28770 := (publicBatchWrapper86_copies899 a h).2.2.1
  have c28771 := (publicBatchWrapper86_copies899 a h).2.2.2.1
  have c28772 := (publicBatchWrapper86_copies899 a h).2.2.2.2.1
  have e_448_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_8
  simp only [← c28770, ← c28771, ← c28772] at e_448_8
  have hr := e_448_8
  linear_combination hr

theorem publicBatchWrapper86_f5216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 39) = a (.wire 16 59) * a (.virt 2862) := by
  have c28773 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.1
  have c28774 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.1
  have c28775 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.1
  have e_448_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_9
  simp only [← c28773, ← c28774, ← c28775] at e_448_9
  have hr := e_448_9
  linear_combination hr

theorem publicBatchWrapper86_f5217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 43) = a (.wire 16 59) * a (.virt 2863) := by
  have c28776 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.1
  have c28777 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.1
  have c28778 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_448_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_10
  simp only [← c28776, ← c28777, ← c28778] at e_448_10
  have hr := e_448_10
  linear_combination hr

theorem publicBatchWrapper86_f5218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 47) = a (.wire 16 59) * a (.virt 2864) := by
  have c28779 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28780 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28781 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_11
  simp only [← c28779, ← c28780, ← c28781] at e_448_11
  have hr := e_448_11
  linear_combination hr

theorem publicBatchWrapper86_f5219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 51) = a (.wire 16 59) * a (.virt 2865) := by
  have c28782 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28783 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28784 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_12
  simp only [← c28782, ← c28783, ← c28784] at e_448_12
  have hr := e_448_12
  linear_combination hr

theorem publicBatchWrapper86_f5220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 55) = a (.wire 16 59) * a (.virt 2866) := by
  have c28785 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28786 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28787 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_13
  simp only [← c28785, ← c28786, ← c28787] at e_448_13
  have hr := e_448_13
  linear_combination hr

theorem publicBatchWrapper86_f5221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 59) = a (.wire 16 59) * a (.virt 2867) := by
  have c28788 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28789 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28790 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_14
  simp only [← c28788, ← c28789, ← c28790] at e_448_14
  have hr := e_448_14
  linear_combination hr

theorem publicBatchWrapper86_f5222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 63) = a (.wire 16 59) * a (.virt 2868) := by
  have c28791 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28792 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28793 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_15
  simp only [← c28791, ← c28792, ← c28793] at e_448_15
  have hr := e_448_15
  linear_combination hr

theorem publicBatchWrapper86_f5223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 67) = a (.wire 16 59) * a (.virt 2869) := by
  have c28794 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28795 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28796 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_16
  simp only [← c28794, ← c28795, ← c28796] at e_448_16
  have hr := e_448_16
  linear_combination hr

theorem publicBatchWrapper86_f5224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 71) = a (.wire 16 59) * a (.virt 2870) := by
  have c28797 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28798 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28799 := (publicBatchWrapper86_copies899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_448_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_17
  simp only [← c28797, ← c28798, ← c28799] at e_448_17
  have hr := e_448_17
  linear_combination hr

theorem publicBatchWrapper86_f5225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 75) = a (.wire 16 59) * a (.virt 2871) := by
  have c28800 := (publicBatchWrapper86_copies900 a h).1
  have c28801 := (publicBatchWrapper86_copies900 a h).2.1
  have c28802 := (publicBatchWrapper86_copies900 a h).2.2.1
  have e_448_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_18
  simp only [← c28800, ← c28801, ← c28802] at e_448_18
  have hr := e_448_18
  linear_combination hr

theorem publicBatchWrapper86_f5226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 79) = a (.wire 16 59) * a (.virt 2872) := by
  have c28803 := (publicBatchWrapper86_copies900 a h).2.2.2.1
  have c28804 := (publicBatchWrapper86_copies900 a h).2.2.2.2.1
  have c28805 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.1
  have e_448_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_19
  simp only [← c28803, ← c28804, ← c28805] at e_448_19
  have hr := e_448_19
  linear_combination hr

theorem publicBatchWrapper86_f5227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 3) = a (.wire 16 59) * a (.virt 2873) := by
  have c28806 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.1
  have c28807 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.1
  have c28808 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.1
  have e_449_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_0
  simp only [← c28806, ← c28807, ← c28808] at e_449_0
  have hr := e_449_0
  linear_combination hr

theorem publicBatchWrapper86_f5228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 7) = a (.wire 16 59) * a (.virt 2874) := by
  have c28809 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.1
  have c28810 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28811 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_1
  simp only [← c28809, ← c28810, ← c28811] at e_449_1
  have hr := e_449_1
  linear_combination hr

theorem publicBatchWrapper86_f5229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 11) = a (.wire 16 59) * a (.virt 2875) := by
  have c28812 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28813 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28814 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_2
  simp only [← c28812, ← c28813, ← c28814] at e_449_2
  have hr := e_449_2
  linear_combination hr

theorem publicBatchWrapper86_f5230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 15) = a (.wire 16 59) * a (.virt 2876) := by
  have c28815 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28816 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28817 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_3
  simp only [← c28815, ← c28816, ← c28817] at e_449_3
  have hr := e_449_3
  linear_combination hr

theorem publicBatchWrapper86_f5231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 19) = a (.wire 16 59) * a (.virt 2877) := by
  have c28818 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28819 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28820 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_4
  simp only [← c28818, ← c28819, ← c28820] at e_449_4
  have hr := e_449_4
  linear_combination hr

theorem publicBatchWrapper86_f5232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 23) = a (.wire 16 59) * a (.virt 2878) := by
  have c28821 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28822 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28823 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_5
  simp only [← c28821, ← c28822, ← c28823] at e_449_5
  have hr := e_449_5
  linear_combination hr

theorem publicBatchWrapper86_f5233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 27) = a (.wire 16 59) * a (.virt 2879) := by
  have c28824 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28825 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28826 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_6
  simp only [← c28824, ← c28825, ← c28826] at e_449_6
  have hr := e_449_6
  linear_combination hr

theorem publicBatchWrapper86_f5234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 31) = a (.wire 16 59) * a (.virt 2880) := by
  have c28827 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28828 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28829 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_7
  simp only [← c28827, ← c28828, ← c28829] at e_449_7
  have hr := e_449_7
  linear_combination hr

theorem publicBatchWrapper86_f5235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 35) = a (.wire 16 59) * a (.virt 2881) := by
  have c28830 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28831 := (publicBatchWrapper86_copies900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28832 := (publicBatchWrapper86_copies901 a h).1
  have e_449_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_8
  simp only [← c28830, ← c28831, ← c28832] at e_449_8
  have hr := e_449_8
  linear_combination hr

theorem publicBatchWrapper86_f5236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 39) = a (.wire 16 59) * a (.virt 2882) := by
  have c28833 := (publicBatchWrapper86_copies901 a h).2.1
  have c28834 := (publicBatchWrapper86_copies901 a h).2.2.1
  have c28835 := (publicBatchWrapper86_copies901 a h).2.2.2.1
  have e_449_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_9
  simp only [← c28833, ← c28834, ← c28835] at e_449_9
  have hr := e_449_9
  linear_combination hr

theorem publicBatchWrapper86_f5237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 43) = a (.wire 16 59) * a (.virt 2883) := by
  have c28836 := (publicBatchWrapper86_copies901 a h).2.2.2.2.1
  have c28837 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.1
  have c28838 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.1
  have e_449_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_10
  simp only [← c28836, ← c28837, ← c28838] at e_449_10
  have hr := e_449_10
  linear_combination hr

theorem publicBatchWrapper86_f5238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 47) = a (.wire 16 59) * a (.virt 2884) := by
  have c28839 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.1
  have c28840 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.1
  have c28841 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.1
  have e_449_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_11
  simp only [← c28839, ← c28840, ← c28841] at e_449_11
  have hr := e_449_11
  linear_combination hr

theorem publicBatchWrapper86_f5239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 51) = a (.wire 16 59) * a (.virt 2885) := by
  have c28842 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28843 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28844 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_12
  simp only [← c28842, ← c28843, ← c28844] at e_449_12
  have hr := e_449_12
  linear_combination hr

theorem publicBatchWrapper86_f5240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 55) = a (.wire 16 59) * a (.virt 2886) := by
  have c28845 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28846 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28847 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_13
  simp only [← c28845, ← c28846, ← c28847] at e_449_13
  have hr := e_449_13
  linear_combination hr

theorem publicBatchWrapper86_f5241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 59) = a (.wire 16 59) * a (.virt 2887) := by
  have c28848 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28849 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28850 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_14
  simp only [← c28848, ← c28849, ← c28850] at e_449_14
  have hr := e_449_14
  linear_combination hr

theorem publicBatchWrapper86_f5242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 63) = a (.wire 16 59) * a (.virt 2888) := by
  have c28851 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28852 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28853 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_15
  simp only [← c28851, ← c28852, ← c28853] at e_449_15
  have hr := e_449_15
  linear_combination hr

theorem publicBatchWrapper86_f5243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 67) = a (.wire 16 59) * a (.virt 2889) := by
  have c28854 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28855 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28856 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_16
  simp only [← c28854, ← c28855, ← c28856] at e_449_16
  have hr := e_449_16
  linear_combination hr

theorem publicBatchWrapper86_f5244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 71) = a (.wire 16 59) * a (.virt 2890) := by
  have c28857 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28858 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28859 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_17
  simp only [← c28857, ← c28858, ← c28859] at e_449_17
  have hr := e_449_17
  linear_combination hr

theorem publicBatchWrapper86_f5245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 75) = a (.wire 16 59) * a (.virt 2891) := by
  have c28860 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28861 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28862 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_18
  simp only [← c28860, ← c28861, ← c28862] at e_449_18
  have hr := e_449_18
  linear_combination hr

theorem publicBatchWrapper86_f5246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 79) = a (.wire 16 59) * a (.virt 2892) := by
  have c28863 := (publicBatchWrapper86_copies901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28864 := (publicBatchWrapper86_copies902 a h).1
  have c28865 := (publicBatchWrapper86_copies902 a h).2.1
  have e_449_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_19
  simp only [← c28863, ← c28864, ← c28865] at e_449_19
  have hr := e_449_19
  linear_combination hr

theorem publicBatchWrapper86_f5247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 3) = a (.wire 16 59) * a (.virt 2893) := by
  have c28866 := (publicBatchWrapper86_copies902 a h).2.2.1
  have c28867 := (publicBatchWrapper86_copies902 a h).2.2.2.1
  have c28868 := (publicBatchWrapper86_copies902 a h).2.2.2.2.1
  have e_450_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_0
  simp only [← c28866, ← c28867, ← c28868] at e_450_0
  have hr := e_450_0
  linear_combination hr

theorem publicBatchWrapper86_f5248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 7) = a (.wire 16 59) * a (.virt 2894) := by
  have c28869 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.1
  have c28870 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.1
  have c28871 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.1
  have e_450_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_1
  simp only [← c28869, ← c28870, ← c28871] at e_450_1
  have hr := e_450_1
  linear_combination hr

theorem publicBatchWrapper86_f5249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 11) = a (.wire 16 59) * a (.virt 2895) := by
  have c28872 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.1
  have c28873 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.1
  have c28874 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_450_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_2
  simp only [← c28872, ← c28873, ← c28874] at e_450_2
  have hr := e_450_2
  linear_combination hr

theorem publicBatchWrapper86_f5250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 15) = a (.wire 16 59) * a (.virt 2896) := by
  have c28875 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28876 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28877 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_3
  simp only [← c28875, ← c28876, ← c28877] at e_450_3
  have hr := e_450_3
  linear_combination hr

theorem publicBatchWrapper86_f5251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 19) = a (.wire 16 59) * a (.virt 2897) := by
  have c28878 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28879 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28880 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_4
  simp only [← c28878, ← c28879, ← c28880] at e_450_4
  have hr := e_450_4
  linear_combination hr

theorem publicBatchWrapper86_f5252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 23) = a (.wire 16 59) * a (.virt 2898) := by
  have c28881 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28882 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28883 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_5
  simp only [← c28881, ← c28882, ← c28883] at e_450_5
  have hr := e_450_5
  linear_combination hr

theorem publicBatchWrapper86_f5253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 27) = a (.wire 16 59) * a (.virt 2899) := by
  have c28884 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28885 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28886 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_6
  simp only [← c28884, ← c28885, ← c28886] at e_450_6
  have hr := e_450_6
  linear_combination hr

theorem publicBatchWrapper86_f5254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 31) = a (.wire 16 59) * a (.virt 2900) := by
  have c28887 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28888 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28889 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_7
  simp only [← c28887, ← c28888, ← c28889] at e_450_7
  have hr := e_450_7
  linear_combination hr

theorem publicBatchWrapper86_f5255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 35) = a (.wire 16 59) * a (.virt 2901) := by
  have c28890 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28891 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28892 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_8
  simp only [← c28890, ← c28891, ← c28892] at e_450_8
  have hr := e_450_8
  linear_combination hr

theorem publicBatchWrapper86_f5256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 39) = a (.wire 16 59) * a (.virt 2902) := by
  have c28893 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28894 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28895 := (publicBatchWrapper86_copies902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_450_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_9
  simp only [← c28893, ← c28894, ← c28895] at e_450_9
  have hr := e_450_9
  linear_combination hr

theorem publicBatchWrapper86_f5257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 43) = a (.wire 16 59) * a (.virt 2903) := by
  have c28896 := (publicBatchWrapper86_copies903 a h).1
  have c28897 := (publicBatchWrapper86_copies903 a h).2.1
  have c28898 := (publicBatchWrapper86_copies903 a h).2.2.1
  have e_450_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_10
  simp only [← c28896, ← c28897, ← c28898] at e_450_10
  have hr := e_450_10
  linear_combination hr

theorem publicBatchWrapper86_f5258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 47) = a (.wire 16 59) * a (.virt 2904) := by
  have c28899 := (publicBatchWrapper86_copies903 a h).2.2.2.1
  have c28900 := (publicBatchWrapper86_copies903 a h).2.2.2.2.1
  have c28901 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.1
  have e_450_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_11
  simp only [← c28899, ← c28900, ← c28901] at e_450_11
  have hr := e_450_11
  linear_combination hr

theorem publicBatchWrapper86_f5259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 51) = a (.wire 16 59) * a (.virt 2905) := by
  have c28902 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.1
  have c28903 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.1
  have c28904 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.1
  have e_450_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_12
  simp only [← c28902, ← c28903, ← c28904] at e_450_12
  have hr := e_450_12
  linear_combination hr

theorem publicBatchWrapper86_f5260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 55) = a (.wire 16 59) * a (.virt 2906) := by
  have c28905 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.1
  have c28906 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28907 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_13
  simp only [← c28905, ← c28906, ← c28907] at e_450_13
  have hr := e_450_13
  linear_combination hr

theorem publicBatchWrapper86_f5261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 59) = a (.wire 16 59) * a (.virt 2907) := by
  have c28908 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28909 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28910 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_14
  simp only [← c28908, ← c28909, ← c28910] at e_450_14
  have hr := e_450_14
  linear_combination hr

theorem publicBatchWrapper86_f5262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 63) = a (.wire 16 59) * a (.virt 2908) := by
  have c28911 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28912 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28913 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_15
  simp only [← c28911, ← c28912, ← c28913] at e_450_15
  have hr := e_450_15
  linear_combination hr

theorem publicBatchWrapper86_f5263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 67) = a (.wire 16 59) * a (.virt 2909) := by
  have c28914 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28915 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28916 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_16
  simp only [← c28914, ← c28915, ← c28916] at e_450_16
  have hr := e_450_16
  linear_combination hr

theorem publicBatchWrapper86_f5264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 71) = a (.wire 16 59) * a (.virt 2910) := by
  have c28917 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28918 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28919 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_17
  simp only [← c28917, ← c28918, ← c28919] at e_450_17
  have hr := e_450_17
  linear_combination hr

theorem publicBatchWrapper86_f5265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 75) = a (.wire 16 59) * a (.virt 2911) := by
  have c28920 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28921 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28922 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_18
  simp only [← c28920, ← c28921, ← c28922] at e_450_18
  have hr := e_450_18
  linear_combination hr

theorem publicBatchWrapper86_f5266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 79) = a (.wire 16 59) * a (.virt 2912) := by
  have c28923 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28924 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28925 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_19
  simp only [← c28923, ← c28924, ← c28925] at e_450_19
  have hr := e_450_19
  linear_combination hr

theorem publicBatchWrapper86_f5267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 3) = a (.wire 16 59) * a (.virt 2913) := by
  have c28926 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28927 := (publicBatchWrapper86_copies903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28928 := (publicBatchWrapper86_copies904 a h).1
  have e_451_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_0
  simp only [← c28926, ← c28927, ← c28928] at e_451_0
  have hr := e_451_0
  linear_combination hr

theorem publicBatchWrapper86_f5268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 7) = a (.wire 16 59) * a (.virt 2914) := by
  have c28929 := (publicBatchWrapper86_copies904 a h).2.1
  have c28930 := (publicBatchWrapper86_copies904 a h).2.2.1
  have c28931 := (publicBatchWrapper86_copies904 a h).2.2.2.1
  have e_451_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_1
  simp only [← c28929, ← c28930, ← c28931] at e_451_1
  have hr := e_451_1
  linear_combination hr

theorem publicBatchWrapper86_f5269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 11) = a (.wire 16 59) * a (.virt 2915) := by
  have c28932 := (publicBatchWrapper86_copies904 a h).2.2.2.2.1
  have c28933 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.1
  have c28934 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.1
  have e_451_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_2
  simp only [← c28932, ← c28933, ← c28934] at e_451_2
  have hr := e_451_2
  linear_combination hr

theorem publicBatchWrapper86_f5270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 15) = a (.wire 16 59) * a (.virt 2916) := by
  have c28935 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.1
  have c28936 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.1
  have c28937 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.1
  have e_451_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_3
  simp only [← c28935, ← c28936, ← c28937] at e_451_3
  have hr := e_451_3
  linear_combination hr

theorem publicBatchWrapper86_f5271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 19) = a (.wire 16 59) * a (.virt 2917) := by
  have c28938 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28939 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28940 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_4
  simp only [← c28938, ← c28939, ← c28940] at e_451_4
  have hr := e_451_4
  linear_combination hr

theorem publicBatchWrapper86_f5272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 23) = a (.wire 16 59) * a (.virt 2918) := by
  have c28941 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28942 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28943 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_5
  simp only [← c28941, ← c28942, ← c28943] at e_451_5
  have hr := e_451_5
  linear_combination hr

theorem publicBatchWrapper86_f5273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 27) = a (.wire 16 59) * a (.virt 2919) := by
  have c28944 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28945 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28946 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_6
  simp only [← c28944, ← c28945, ← c28946] at e_451_6
  have hr := e_451_6
  linear_combination hr

theorem publicBatchWrapper86_f5274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 31) = a (.wire 16 59) * a (.virt 2920) := by
  have c28947 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28948 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28949 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_7
  simp only [← c28947, ← c28948, ← c28949] at e_451_7
  have hr := e_451_7
  linear_combination hr

theorem publicBatchWrapper86_f5275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 35) = a (.wire 16 59) * a (.virt 2921) := by
  have c28950 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28951 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28952 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_8
  simp only [← c28950, ← c28951, ← c28952] at e_451_8
  have hr := e_451_8
  linear_combination hr

theorem publicBatchWrapper86_f5276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 39) = a (.wire 16 59) * a (.virt 2922) := by
  have c28953 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28954 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28955 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_9
  simp only [← c28953, ← c28954, ← c28955] at e_451_9
  have hr := e_451_9
  linear_combination hr

theorem publicBatchWrapper86_f5277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 43) = a (.wire 16 59) * a (.virt 2923) := by
  have c28956 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28957 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28958 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_10
  simp only [← c28956, ← c28957, ← c28958] at e_451_10
  have hr := e_451_10
  linear_combination hr

theorem publicBatchWrapper86_f5278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 47) = a (.wire 16 59) * a (.virt 2924) := by
  have c28959 := (publicBatchWrapper86_copies904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28960 := (publicBatchWrapper86_copies905 a h).1
  have c28961 := (publicBatchWrapper86_copies905 a h).2.1
  have e_451_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_11
  simp only [← c28959, ← c28960, ← c28961] at e_451_11
  have hr := e_451_11
  linear_combination hr

theorem publicBatchWrapper86_f5279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 51) = a (.wire 16 59) * a (.virt 2925) := by
  have c28962 := (publicBatchWrapper86_copies905 a h).2.2.1
  have c28963 := (publicBatchWrapper86_copies905 a h).2.2.2.1
  have c28964 := (publicBatchWrapper86_copies905 a h).2.2.2.2.1
  have e_451_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_12
  simp only [← c28962, ← c28963, ← c28964] at e_451_12
  have hr := e_451_12
  linear_combination hr

theorem publicBatchWrapper86_f5280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 55) = a (.wire 16 59) * a (.virt 2926) := by
  have c28965 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.1
  have c28966 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.1
  have c28967 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.1
  have e_451_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_13
  simp only [← c28965, ← c28966, ← c28967] at e_451_13
  have hr := e_451_13
  linear_combination hr

theorem publicBatchWrapper86_f5281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 59) = a (.wire 16 59) * a (.virt 2927) := by
  have c28968 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.1
  have c28969 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.1
  have c28970 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_451_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_14
  simp only [← c28968, ← c28969, ← c28970] at e_451_14
  have hr := e_451_14
  linear_combination hr

theorem publicBatchWrapper86_f5282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 63) = a (.wire 16 59) * a (.virt 2928) := by
  have c28971 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28972 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28973 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_15
  simp only [← c28971, ← c28972, ← c28973] at e_451_15
  have hr := e_451_15
  linear_combination hr

theorem publicBatchWrapper86_f5283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 67) = a (.wire 16 59) * a (.virt 2929) := by
  have c28974 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28975 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28976 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_16
  simp only [← c28974, ← c28975, ← c28976] at e_451_16
  have hr := e_451_16
  linear_combination hr

theorem publicBatchWrapper86_f5284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 71) = a (.wire 16 59) * a (.virt 2930) := by
  have c28977 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28978 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28979 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_17
  simp only [← c28977, ← c28978, ← c28979] at e_451_17
  have hr := e_451_17
  linear_combination hr

theorem publicBatchWrapper86_f5285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 75) = a (.wire 16 59) * a (.virt 2931) := by
  have c28980 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28981 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28982 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_18
  simp only [← c28980, ← c28981, ← c28982] at e_451_18
  have hr := e_451_18
  linear_combination hr

theorem publicBatchWrapper86_f5286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 79) = a (.wire 16 59) * a (.virt 2932) := by
  have c28983 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28984 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28985 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_19
  simp only [← c28983, ← c28984, ← c28985] at e_451_19
  have hr := e_451_19
  linear_combination hr

theorem publicBatchWrapper86_f5287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 3) = a (.wire 16 59) * a (.virt 2933) := by
  have c28986 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28987 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28988 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_0
  simp only [← c28986, ← c28987, ← c28988] at e_452_0
  have hr := e_452_0
  linear_combination hr

theorem publicBatchWrapper86_f5288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 7) = a (.wire 16 59) * a (.virt 2934) := by
  have c28989 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28990 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28991 := (publicBatchWrapper86_copies905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_452_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_1
  simp only [← c28989, ← c28990, ← c28991] at e_452_1
  have hr := e_452_1
  linear_combination hr

theorem publicBatchWrapper86_f5289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 11) = a (.wire 16 59) * a (.virt 2935) := by
  have c28992 := (publicBatchWrapper86_copies906 a h).1
  have c28993 := (publicBatchWrapper86_copies906 a h).2.1
  have c28994 := (publicBatchWrapper86_copies906 a h).2.2.1
  have e_452_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_2
  simp only [← c28992, ← c28993, ← c28994] at e_452_2
  have hr := e_452_2
  linear_combination hr

theorem publicBatchWrapper86_f5290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 15) = a (.wire 16 59) * a (.virt 2936) := by
  have c28995 := (publicBatchWrapper86_copies906 a h).2.2.2.1
  have c28996 := (publicBatchWrapper86_copies906 a h).2.2.2.2.1
  have c28997 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.1
  have e_452_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_3
  simp only [← c28995, ← c28996, ← c28997] at e_452_3
  have hr := e_452_3
  linear_combination hr

theorem publicBatchWrapper86_f5291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 19) = a (.wire 16 59) * a (.virt 2937) := by
  have c28998 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.1
  have c28999 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.1
  have c29000 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.1
  have e_452_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_4
  simp only [← c28998, ← c28999, ← c29000] at e_452_4
  have hr := e_452_4
  linear_combination hr

theorem publicBatchWrapper86_f5292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 23) = a (.wire 16 59) * a (.virt 2938) := by
  have c29001 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.1
  have c29002 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29003 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_5
  simp only [← c29001, ← c29002, ← c29003] at e_452_5
  have hr := e_452_5
  linear_combination hr

theorem publicBatchWrapper86_f5293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 27) = a (.wire 16 59) * a (.virt 2939) := by
  have c29004 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29005 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29006 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_6
  simp only [← c29004, ← c29005, ← c29006] at e_452_6
  have hr := e_452_6
  linear_combination hr

theorem publicBatchWrapper86_f5294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 31) = a (.wire 16 59) * a (.virt 2940) := by
  have c29007 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29008 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29009 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_7
  simp only [← c29007, ← c29008, ← c29009] at e_452_7
  have hr := e_452_7
  linear_combination hr

theorem publicBatchWrapper86_f5295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 35) = a (.wire 16 59) * a (.virt 2941) := by
  have c29010 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29011 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29012 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_8
  simp only [← c29010, ← c29011, ← c29012] at e_452_8
  have hr := e_452_8
  linear_combination hr

theorem publicBatchWrapper86_f5296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 39) = a (.wire 16 59) * a (.virt 2942) := by
  have c29013 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29014 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29015 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_9
  simp only [← c29013, ← c29014, ← c29015] at e_452_9
  have hr := e_452_9
  linear_combination hr

theorem publicBatchWrapper86_f5297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 43) = a (.wire 16 59) * a (.virt 2943) := by
  have c29016 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29017 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29018 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_10
  simp only [← c29016, ← c29017, ← c29018] at e_452_10
  have hr := e_452_10
  linear_combination hr

theorem publicBatchWrapper86_f5298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 47) = a (.wire 16 59) * a (.virt 2944) := by
  have c29019 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29020 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29021 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_11
  simp only [← c29019, ← c29020, ← c29021] at e_452_11
  have hr := e_452_11
  linear_combination hr

theorem publicBatchWrapper86_f5299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 51) = a (.wire 16 59) * a (.virt 2945) := by
  have c29022 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29023 := (publicBatchWrapper86_copies906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29024 := (publicBatchWrapper86_copies907 a h).1
  have e_452_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_12
  simp only [← c29022, ← c29023, ← c29024] at e_452_12
  have hr := e_452_12
  linear_combination hr

theorem publicBatchWrapper86_f5300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 55) = a (.wire 16 59) * a (.virt 2946) := by
  have c29025 := (publicBatchWrapper86_copies907 a h).2.1
  have c29026 := (publicBatchWrapper86_copies907 a h).2.2.1
  have c29027 := (publicBatchWrapper86_copies907 a h).2.2.2.1
  have e_452_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_13
  simp only [← c29025, ← c29026, ← c29027] at e_452_13
  have hr := e_452_13
  linear_combination hr

theorem publicBatchWrapper86_f5301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 59) = a (.wire 16 59) * a (.virt 2947) := by
  have c29028 := (publicBatchWrapper86_copies907 a h).2.2.2.2.1
  have c29029 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.1
  have c29030 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.1
  have e_452_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_14
  simp only [← c29028, ← c29029, ← c29030] at e_452_14
  have hr := e_452_14
  linear_combination hr

theorem publicBatchWrapper86_f5302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 63) = a (.wire 16 59) * a (.virt 2948) := by
  have c29031 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.1
  have c29032 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.1
  have c29033 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.1
  have e_452_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_15
  simp only [← c29031, ← c29032, ← c29033] at e_452_15
  have hr := e_452_15
  linear_combination hr

theorem publicBatchWrapper86_f5303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 67) = a (.wire 16 59) * a (.virt 2949) := by
  have c29034 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29035 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29036 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_16
  simp only [← c29034, ← c29035, ← c29036] at e_452_16
  have hr := e_452_16
  linear_combination hr

theorem publicBatchWrapper86_f5304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 71) = a (.wire 16 59) * a (.virt 2950) := by
  have c29037 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29038 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29039 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_17
  simp only [← c29037, ← c29038, ← c29039] at e_452_17
  have hr := e_452_17
  linear_combination hr

theorem publicBatchWrapper86_f5305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 75) = a (.wire 16 59) * a (.virt 2951) := by
  have c29040 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29041 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29042 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_18
  simp only [← c29040, ← c29041, ← c29042] at e_452_18
  have hr := e_452_18
  linear_combination hr

theorem publicBatchWrapper86_f5306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 79) = a (.wire 16 59) * a (.virt 2952) := by
  have c29043 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29044 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29045 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_19
  simp only [← c29043, ← c29044, ← c29045] at e_452_19
  have hr := e_452_19
  linear_combination hr

theorem publicBatchWrapper86_f5307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 3) = a (.wire 16 59) * a (.virt 2953) := by
  have c29046 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29047 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29048 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_0
  simp only [← c29046, ← c29047, ← c29048] at e_453_0
  have hr := e_453_0
  linear_combination hr

theorem publicBatchWrapper86_f5308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 7) = a (.wire 16 59) * a (.virt 2954) := by
  have c29049 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29050 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29051 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_1
  simp only [← c29049, ← c29050, ← c29051] at e_453_1
  have hr := e_453_1
  linear_combination hr

theorem publicBatchWrapper86_f5309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 11) = a (.wire 16 59) * a (.virt 2955) := by
  have c29052 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29053 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29054 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_2
  simp only [← c29052, ← c29053, ← c29054] at e_453_2
  have hr := e_453_2
  linear_combination hr

theorem publicBatchWrapper86_f5310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 15) = a (.wire 16 59) * a (.virt 2956) := by
  have c29055 := (publicBatchWrapper86_copies907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29056 := (publicBatchWrapper86_copies908 a h).1
  have c29057 := (publicBatchWrapper86_copies908 a h).2.1
  have e_453_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_3
  simp only [← c29055, ← c29056, ← c29057] at e_453_3
  have hr := e_453_3
  linear_combination hr

theorem publicBatchWrapper86_f5311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 19) = a (.wire 16 59) * a (.virt 2957) := by
  have c29058 := (publicBatchWrapper86_copies908 a h).2.2.1
  have c29059 := (publicBatchWrapper86_copies908 a h).2.2.2.1
  have c29060 := (publicBatchWrapper86_copies908 a h).2.2.2.2.1
  have e_453_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_4
  simp only [← c29058, ← c29059, ← c29060] at e_453_4
  have hr := e_453_4
  linear_combination hr

theorem publicBatchWrapper86_f5312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 23) = a (.wire 16 59) * a (.virt 2958) := by
  have c29061 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.1
  have c29062 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.1
  have c29063 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.1
  have e_453_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_5
  simp only [← c29061, ← c29062, ← c29063] at e_453_5
  have hr := e_453_5
  linear_combination hr

theorem publicBatchWrapper86_f5313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 27) = a (.wire 16 59) * a (.virt 2959) := by
  have c29064 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.1
  have c29065 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.1
  have c29066 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_453_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_6
  simp only [← c29064, ← c29065, ← c29066] at e_453_6
  have hr := e_453_6
  linear_combination hr

theorem publicBatchWrapper86_f5314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 31) = a (.wire 16 59) * a (.virt 2960) := by
  have c29067 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29068 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29069 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_7
  simp only [← c29067, ← c29068, ← c29069] at e_453_7
  have hr := e_453_7
  linear_combination hr

theorem publicBatchWrapper86_f5315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 35) = a (.wire 16 59) * a (.virt 2961) := by
  have c29070 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29071 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29072 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_8
  simp only [← c29070, ← c29071, ← c29072] at e_453_8
  have hr := e_453_8
  linear_combination hr

theorem publicBatchWrapper86_f5316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 39) = a (.wire 16 59) * a (.virt 2962) := by
  have c29073 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29074 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29075 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_9
  simp only [← c29073, ← c29074, ← c29075] at e_453_9
  have hr := e_453_9
  linear_combination hr

theorem publicBatchWrapper86_f5317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 43) = a (.wire 16 59) * a (.virt 2963) := by
  have c29076 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29077 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29078 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_10
  simp only [← c29076, ← c29077, ← c29078] at e_453_10
  have hr := e_453_10
  linear_combination hr

theorem publicBatchWrapper86_f5318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 47) = a (.wire 16 59) * a (.virt 2964) := by
  have c29079 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29080 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29081 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_11
  simp only [← c29079, ← c29080, ← c29081] at e_453_11
  have hr := e_453_11
  linear_combination hr

theorem publicBatchWrapper86_f5319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 51) = a (.wire 16 59) * a (.virt 2965) := by
  have c29082 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29083 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29084 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_12
  simp only [← c29082, ← c29083, ← c29084] at e_453_12
  have hr := e_453_12
  linear_combination hr

theorem publicBatchWrapper86_f5320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 55) = a (.wire 16 59) * a (.virt 2966) := by
  have c29085 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29086 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29087 := (publicBatchWrapper86_copies908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_453_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_13
  simp only [← c29085, ← c29086, ← c29087] at e_453_13
  have hr := e_453_13
  linear_combination hr

theorem publicBatchWrapper86_f5321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 59) = a (.wire 16 59) * a (.virt 2967) := by
  have c29088 := (publicBatchWrapper86_copies909 a h).1
  have c29089 := (publicBatchWrapper86_copies909 a h).2.1
  have c29090 := (publicBatchWrapper86_copies909 a h).2.2.1
  have e_453_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_14
  simp only [← c29088, ← c29089, ← c29090] at e_453_14
  have hr := e_453_14
  linear_combination hr

theorem publicBatchWrapper86_f5322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 63) = a (.wire 16 59) * a (.virt 2968) := by
  have c29091 := (publicBatchWrapper86_copies909 a h).2.2.2.1
  have c29092 := (publicBatchWrapper86_copies909 a h).2.2.2.2.1
  have c29093 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.1
  have e_453_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_15
  simp only [← c29091, ← c29092, ← c29093] at e_453_15
  have hr := e_453_15
  linear_combination hr

theorem publicBatchWrapper86_f5323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 67) = a (.wire 16 59) * a (.virt 2969) := by
  have c29094 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.1
  have c29095 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.1
  have c29096 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.1
  have e_453_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_16
  simp only [← c29094, ← c29095, ← c29096] at e_453_16
  have hr := e_453_16
  linear_combination hr

theorem publicBatchWrapper86_f5324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 71) = a (.wire 18 15) * a (.virt 3010) := by
  have c29097 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.1
  have c29098 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29099 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_17
  simp only [← c29097, ← c29098, ← c29099] at e_453_17
  have hr := e_453_17
  linear_combination hr

theorem publicBatchWrapper86_f5325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 75) = a (.wire 18 15) * a (.virt 3011) := by
  have c29100 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29101 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29102 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_18
  simp only [← c29100, ← c29101, ← c29102] at e_453_18
  have hr := e_453_18
  linear_combination hr

theorem publicBatchWrapper86_f5326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 79) = a (.wire 18 15) * a (.virt 3012) := by
  have c29103 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29104 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29105 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_19
  simp only [← c29103, ← c29104, ← c29105] at e_453_19
  have hr := e_453_19
  linear_combination hr

theorem publicBatchWrapper86_f5327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 3) = a (.wire 18 15) * a (.virt 3013) := by
  have c29106 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29107 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29108 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_0
  simp only [← c29106, ← c29107, ← c29108] at e_454_0
  have hr := e_454_0
  linear_combination hr

theorem publicBatchWrapper86_f5328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 7) = a (.wire 18 15) * a (.virt 3014) := by
  have c29109 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29110 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29111 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_1
  simp only [← c29109, ← c29110, ← c29111] at e_454_1
  have hr := e_454_1
  linear_combination hr

theorem publicBatchWrapper86_f5329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 11) = a (.wire 18 15) * a (.virt 3015) := by
  have c29112 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29113 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29114 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_2
  simp only [← c29112, ← c29113, ← c29114] at e_454_2
  have hr := e_454_2
  linear_combination hr

theorem publicBatchWrapper86_f5330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 15) = a (.wire 18 15) * a (.virt 3016) := by
  have c29115 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29116 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29117 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_3
  simp only [← c29115, ← c29116, ← c29117] at e_454_3
  have hr := e_454_3
  linear_combination hr

theorem publicBatchWrapper86_f5331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 19) = a (.wire 18 15) * a (.virt 3017) := by
  have c29118 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29119 := (publicBatchWrapper86_copies909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29120 := (publicBatchWrapper86_copies910 a h).1
  have e_454_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_4
  simp only [← c29118, ← c29119, ← c29120] at e_454_4
  have hr := e_454_4
  linear_combination hr

theorem publicBatchWrapper86_f5332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 23) = a (.wire 18 15) * a (.virt 3018) := by
  have c29121 := (publicBatchWrapper86_copies910 a h).2.1
  have c29122 := (publicBatchWrapper86_copies910 a h).2.2.1
  have c29123 := (publicBatchWrapper86_copies910 a h).2.2.2.1
  have e_454_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_5
  simp only [← c29121, ← c29122, ← c29123] at e_454_5
  have hr := e_454_5
  linear_combination hr

theorem publicBatchWrapper86_f5333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 27) = a (.wire 18 15) * a (.virt 3019) := by
  have c29124 := (publicBatchWrapper86_copies910 a h).2.2.2.2.1
  have c29125 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.1
  have c29126 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.1
  have e_454_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_6
  simp only [← c29124, ← c29125, ← c29126] at e_454_6
  have hr := e_454_6
  linear_combination hr

theorem publicBatchWrapper86_f5334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 31) = a (.wire 18 15) * a (.virt 3020) := by
  have c29127 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.1
  have c29128 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.1
  have c29129 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.1
  have e_454_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_7
  simp only [← c29127, ← c29128, ← c29129] at e_454_7
  have hr := e_454_7
  linear_combination hr

theorem publicBatchWrapper86_f5335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 35) = a (.wire 18 15) * a (.virt 3021) := by
  have c29130 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29131 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29132 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_8
  simp only [← c29130, ← c29131, ← c29132] at e_454_8
  have hr := e_454_8
  linear_combination hr

theorem publicBatchWrapper86_f5336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 39) = a (.wire 18 15) * a (.virt 3022) := by
  have c29133 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29134 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29135 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_9
  simp only [← c29133, ← c29134, ← c29135] at e_454_9
  have hr := e_454_9
  linear_combination hr

theorem publicBatchWrapper86_f5337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 43) = a (.wire 18 15) * a (.virt 3023) := by
  have c29136 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29137 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29138 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_10
  simp only [← c29136, ← c29137, ← c29138] at e_454_10
  have hr := e_454_10
  linear_combination hr

theorem publicBatchWrapper86_f5338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 47) = a (.wire 18 15) * a (.virt 3024) := by
  have c29139 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29140 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29141 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_11
  simp only [← c29139, ← c29140, ← c29141] at e_454_11
  have hr := e_454_11
  linear_combination hr

theorem publicBatchWrapper86_f5339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 51) = a (.wire 18 15) * a (.virt 3025) := by
  have c29142 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29143 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29144 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_12
  simp only [← c29142, ← c29143, ← c29144] at e_454_12
  have hr := e_454_12
  linear_combination hr

theorem publicBatchWrapper86_f5340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 55) = a (.wire 18 15) * a (.virt 3026) := by
  have c29145 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29146 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29147 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_13
  simp only [← c29145, ← c29146, ← c29147] at e_454_13
  have hr := e_454_13
  linear_combination hr

theorem publicBatchWrapper86_f5341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 59) = a (.wire 18 15) * a (.virt 3027) := by
  have c29148 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29149 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29150 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_14
  simp only [← c29148, ← c29149, ← c29150] at e_454_14
  have hr := e_454_14
  linear_combination hr

theorem publicBatchWrapper86_f5342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 63) = a (.wire 18 15) * a (.virt 3028) := by
  have c29151 := (publicBatchWrapper86_copies910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29152 := (publicBatchWrapper86_copies911 a h).1
  have c29153 := (publicBatchWrapper86_copies911 a h).2.1
  have e_454_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_15
  simp only [← c29151, ← c29152, ← c29153] at e_454_15
  have hr := e_454_15
  linear_combination hr

theorem publicBatchWrapper86_f5343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 67) = a (.wire 18 15) * a (.virt 3029) := by
  have c29154 := (publicBatchWrapper86_copies911 a h).2.2.1
  have c29155 := (publicBatchWrapper86_copies911 a h).2.2.2.1
  have c29156 := (publicBatchWrapper86_copies911 a h).2.2.2.2.1
  have e_454_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_16
  simp only [← c29154, ← c29155, ← c29156] at e_454_16
  have hr := e_454_16
  linear_combination hr

theorem publicBatchWrapper86_f5344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 71) = a (.wire 18 15) * a (.virt 3030) := by
  have c29157 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.1
  have c29158 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.1
  have c29159 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.1
  have e_454_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_17
  simp only [← c29157, ← c29158, ← c29159] at e_454_17
  have hr := e_454_17
  linear_combination hr

theorem publicBatchWrapper86_f5345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 75) = a (.wire 18 15) * a (.virt 3031) := by
  have c29160 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.1
  have c29161 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.1
  have c29162 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_454_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_18
  simp only [← c29160, ← c29161, ← c29162] at e_454_18
  have hr := e_454_18
  linear_combination hr

theorem publicBatchWrapper86_f5346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 454 79) = a (.wire 18 15) * a (.virt 3032) := by
  have c29163 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29164 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29165 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_454_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row454 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_454_19
  simp only [← c29163, ← c29164, ← c29165] at e_454_19
  have hr := e_454_19
  linear_combination hr

theorem publicBatchWrapper86_f5347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 3) = a (.wire 18 15) * a (.virt 3033) := by
  have c29166 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29167 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29168 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_0
  simp only [← c29166, ← c29167, ← c29168] at e_455_0
  have hr := e_455_0
  linear_combination hr

theorem publicBatchWrapper86_f5348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 7) = a (.wire 18 15) * a (.virt 3034) := by
  have c29169 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29170 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29171 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_1
  simp only [← c29169, ← c29170, ← c29171] at e_455_1
  have hr := e_455_1
  linear_combination hr

theorem publicBatchWrapper86_f5349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 11) = a (.wire 18 15) * a (.virt 3035) := by
  have c29172 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29173 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29174 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_2
  simp only [← c29172, ← c29173, ← c29174] at e_455_2
  have hr := e_455_2
  linear_combination hr

theorem publicBatchWrapper86_f5350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 15) = a (.wire 18 15) * a (.virt 3036) := by
  have c29175 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29176 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29177 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_3
  simp only [← c29175, ← c29176, ← c29177] at e_455_3
  have hr := e_455_3
  linear_combination hr

theorem publicBatchWrapper86_f5351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 19) = a (.wire 18 15) * a (.virt 3037) := by
  have c29178 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29179 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29180 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_4
  simp only [← c29178, ← c29179, ← c29180] at e_455_4
  have hr := e_455_4
  linear_combination hr

theorem publicBatchWrapper86_f5352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 23) = a (.wire 18 15) * a (.virt 3038) := by
  have c29181 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29182 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29183 := (publicBatchWrapper86_copies911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_455_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_5
  simp only [← c29181, ← c29182, ← c29183] at e_455_5
  have hr := e_455_5
  linear_combination hr

theorem publicBatchWrapper86_f5353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 27) = a (.wire 18 15) * a (.virt 3039) := by
  have c29184 := (publicBatchWrapper86_copies912 a h).1
  have c29185 := (publicBatchWrapper86_copies912 a h).2.1
  have c29186 := (publicBatchWrapper86_copies912 a h).2.2.1
  have e_455_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_6
  simp only [← c29184, ← c29185, ← c29186] at e_455_6
  have hr := e_455_6
  linear_combination hr

theorem publicBatchWrapper86_f5354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 31) = a (.wire 18 15) * a (.virt 3040) := by
  have c29187 := (publicBatchWrapper86_copies912 a h).2.2.2.1
  have c29188 := (publicBatchWrapper86_copies912 a h).2.2.2.2.1
  have c29189 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.1
  have e_455_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_7
  simp only [← c29187, ← c29188, ← c29189] at e_455_7
  have hr := e_455_7
  linear_combination hr

theorem publicBatchWrapper86_f5355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 35) = a (.wire 18 15) * a (.virt 3041) := by
  have c29190 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.1
  have c29191 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.1
  have c29192 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.1
  have e_455_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_8
  simp only [← c29190, ← c29191, ← c29192] at e_455_8
  have hr := e_455_8
  linear_combination hr

theorem publicBatchWrapper86_f5356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 39) = a (.wire 18 15) * a (.virt 3042) := by
  have c29193 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.1
  have c29194 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29195 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_9
  simp only [← c29193, ← c29194, ← c29195] at e_455_9
  have hr := e_455_9
  linear_combination hr

theorem publicBatchWrapper86_f5357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 43) = a (.wire 18 15) * a (.virt 3043) := by
  have c29196 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29197 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29198 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_10
  simp only [← c29196, ← c29197, ← c29198] at e_455_10
  have hr := e_455_10
  linear_combination hr

theorem publicBatchWrapper86_f5358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 47) = a (.wire 18 15) * a (.virt 3044) := by
  have c29199 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29200 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29201 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_11
  simp only [← c29199, ← c29200, ← c29201] at e_455_11
  have hr := e_455_11
  linear_combination hr

theorem publicBatchWrapper86_f5359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 51) = a (.wire 18 15) * a (.virt 3045) := by
  have c29202 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29203 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29204 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_12
  simp only [← c29202, ← c29203, ← c29204] at e_455_12
  have hr := e_455_12
  linear_combination hr

theorem publicBatchWrapper86_f5360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 55) = a (.wire 18 15) * a (.virt 3046) := by
  have c29205 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29206 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29207 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_13
  simp only [← c29205, ← c29206, ← c29207] at e_455_13
  have hr := e_455_13
  linear_combination hr

theorem publicBatchWrapper86_f5361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 59) = a (.wire 18 15) * a (.virt 3047) := by
  have c29208 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29209 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29210 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_14
  simp only [← c29208, ← c29209, ← c29210] at e_455_14
  have hr := e_455_14
  linear_combination hr

theorem publicBatchWrapper86_f5362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 63) = a (.wire 18 15) * a (.virt 3048) := by
  have c29211 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29212 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29213 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_455_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_15
  simp only [← c29211, ← c29212, ← c29213] at e_455_15
  have hr := e_455_15
  linear_combination hr

theorem publicBatchWrapper86_f5363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 67) = a (.wire 18 15) * a (.virt 3049) := by
  have c29214 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29215 := (publicBatchWrapper86_copies912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29216 := (publicBatchWrapper86_copies913 a h).1
  have e_455_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_16
  simp only [← c29214, ← c29215, ← c29216] at e_455_16
  have hr := e_455_16
  linear_combination hr

theorem publicBatchWrapper86_f5364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 71) = a (.wire 18 15) * a (.virt 3050) := by
  have c29217 := (publicBatchWrapper86_copies913 a h).2.1
  have c29218 := (publicBatchWrapper86_copies913 a h).2.2.1
  have c29219 := (publicBatchWrapper86_copies913 a h).2.2.2.1
  have e_455_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_17
  simp only [← c29217, ← c29218, ← c29219] at e_455_17
  have hr := e_455_17
  linear_combination hr

theorem publicBatchWrapper86_f5365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 75) = a (.wire 18 15) * a (.virt 3051) := by
  have c29220 := (publicBatchWrapper86_copies913 a h).2.2.2.2.1
  have c29221 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.1
  have c29222 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.1
  have e_455_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_18
  simp only [← c29220, ← c29221, ← c29222] at e_455_18
  have hr := e_455_18
  linear_combination hr

theorem publicBatchWrapper86_f5366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 455 79) = a (.wire 18 15) * a (.virt 3052) := by
  have c29223 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.1
  have c29224 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.1
  have c29225 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.1
  have e_455_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row455 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_455_19
  simp only [← c29223, ← c29224, ← c29225] at e_455_19
  have hr := e_455_19
  linear_combination hr

theorem publicBatchWrapper86_f5367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 3) = a (.wire 18 15) * a (.virt 3053) := by
  have c29226 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29227 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29228 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_0
  simp only [← c29226, ← c29227, ← c29228] at e_456_0
  have hr := e_456_0
  linear_combination hr

theorem publicBatchWrapper86_f5368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 7) = a (.wire 18 15) * a (.virt 3054) := by
  have c29229 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29230 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29231 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_1
  simp only [← c29229, ← c29230, ← c29231] at e_456_1
  have hr := e_456_1
  linear_combination hr

theorem publicBatchWrapper86_f5369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 11) = a (.wire 18 15) * a (.virt 3055) := by
  have c29232 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29233 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29234 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_2
  simp only [← c29232, ← c29233, ← c29234] at e_456_2
  have hr := e_456_2
  linear_combination hr

theorem publicBatchWrapper86_f5370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 15) = a (.wire 18 15) * a (.virt 3056) := by
  have c29235 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29236 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29237 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_3
  simp only [← c29235, ← c29236, ← c29237] at e_456_3
  have hr := e_456_3
  linear_combination hr

theorem publicBatchWrapper86_f5371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 19) = a (.wire 18 15) * a (.virt 3057) := by
  have c29238 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29239 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29240 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_4
  simp only [← c29238, ← c29239, ← c29240] at e_456_4
  have hr := e_456_4
  linear_combination hr

theorem publicBatchWrapper86_f5372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 23) = a (.wire 18 15) * a (.virt 3058) := by
  have c29241 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29242 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29243 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_5
  simp only [← c29241, ← c29242, ← c29243] at e_456_5
  have hr := e_456_5
  linear_combination hr

theorem publicBatchWrapper86_f5373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 27) = a (.wire 18 15) * a (.virt 3059) := by
  have c29244 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29245 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29246 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_6
  simp only [← c29244, ← c29245, ← c29246] at e_456_6
  have hr := e_456_6
  linear_combination hr

theorem publicBatchWrapper86_f5374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 31) = a (.wire 18 15) * a (.virt 3060) := by
  have c29247 := (publicBatchWrapper86_copies913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29248 := (publicBatchWrapper86_copies914 a h).1
  have c29249 := (publicBatchWrapper86_copies914 a h).2.1
  have e_456_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_7
  simp only [← c29247, ← c29248, ← c29249] at e_456_7
  have hr := e_456_7
  linear_combination hr

theorem publicBatchWrapper86_f5375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 35) = a (.wire 18 15) * a (.virt 3061) := by
  have c29250 := (publicBatchWrapper86_copies914 a h).2.2.1
  have c29251 := (publicBatchWrapper86_copies914 a h).2.2.2.1
  have c29252 := (publicBatchWrapper86_copies914 a h).2.2.2.2.1
  have e_456_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_8
  simp only [← c29250, ← c29251, ← c29252] at e_456_8
  have hr := e_456_8
  linear_combination hr

theorem publicBatchWrapper86_f5376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 39) = a (.wire 18 15) * a (.virt 3062) := by
  have c29253 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.1
  have c29254 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.1
  have c29255 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.1
  have e_456_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_9
  simp only [← c29253, ← c29254, ← c29255] at e_456_9
  have hr := e_456_9
  linear_combination hr

theorem publicBatchWrapper86_f5377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 43) = a (.wire 18 15) * a (.virt 3063) := by
  have c29256 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.1
  have c29257 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.1
  have c29258 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_456_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_10
  simp only [← c29256, ← c29257, ← c29258] at e_456_10
  have hr := e_456_10
  linear_combination hr

theorem publicBatchWrapper86_f5378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 47) = a (.wire 18 15) * a (.virt 3064) := by
  have c29259 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29260 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29261 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_11
  simp only [← c29259, ← c29260, ← c29261] at e_456_11
  have hr := e_456_11
  linear_combination hr

theorem publicBatchWrapper86_f5379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 51) = a (.wire 18 15) * a (.virt 3065) := by
  have c29262 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29263 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29264 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_12
  simp only [← c29262, ← c29263, ← c29264] at e_456_12
  have hr := e_456_12
  linear_combination hr

theorem publicBatchWrapper86_f5380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 55) = a (.wire 18 15) * a (.virt 3066) := by
  have c29265 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29266 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29267 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_13
  simp only [← c29265, ← c29266, ← c29267] at e_456_13
  have hr := e_456_13
  linear_combination hr

theorem publicBatchWrapper86_f5381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 59) = a (.wire 18 15) * a (.virt 3067) := by
  have c29268 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29269 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29270 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_14
  simp only [← c29268, ← c29269, ← c29270] at e_456_14
  have hr := e_456_14
  linear_combination hr

theorem publicBatchWrapper86_f5382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 63) = a (.wire 18 15) * a (.virt 3068) := by
  have c29271 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29272 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29273 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_15
  simp only [← c29271, ← c29272, ← c29273] at e_456_15
  have hr := e_456_15
  linear_combination hr

theorem publicBatchWrapper86_f5383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 67) = a (.wire 18 15) * a (.virt 3069) := by
  have c29274 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29275 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29276 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_456_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_16
  simp only [← c29274, ← c29275, ← c29276] at e_456_16
  have hr := e_456_16
  linear_combination hr

theorem publicBatchWrapper86_f5384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 71) = a (.wire 18 15) * a (.virt 3070) := by
  have c29277 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29278 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29279 := (publicBatchWrapper86_copies914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_456_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_17
  simp only [← c29277, ← c29278, ← c29279] at e_456_17
  have hr := e_456_17
  linear_combination hr

theorem publicBatchWrapper86_f5385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 75) = a (.wire 18 15) * a (.virt 3071) := by
  have c29280 := (publicBatchWrapper86_copies915 a h).1
  have c29281 := (publicBatchWrapper86_copies915 a h).2.1
  have c29282 := (publicBatchWrapper86_copies915 a h).2.2.1
  have e_456_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_18
  simp only [← c29280, ← c29281, ← c29282] at e_456_18
  have hr := e_456_18
  linear_combination hr

theorem publicBatchWrapper86_f5386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 456 79) = a (.wire 18 15) * a (.virt 3072) := by
  have c29283 := (publicBatchWrapper86_copies915 a h).2.2.2.1
  have c29284 := (publicBatchWrapper86_copies915 a h).2.2.2.2.1
  have c29285 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.1
  have e_456_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row456 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_456_19
  simp only [← c29283, ← c29284, ← c29285] at e_456_19
  have hr := e_456_19
  linear_combination hr

theorem publicBatchWrapper86_f5387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 3) = a (.wire 18 15) * a (.virt 3073) := by
  have c29286 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.1
  have c29287 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.1
  have c29288 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.1
  have e_457_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_0
  simp only [← c29286, ← c29287, ← c29288] at e_457_0
  have hr := e_457_0
  linear_combination hr

theorem publicBatchWrapper86_f5388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 7) = a (.wire 18 15) * a (.virt 3074) := by
  have c29289 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.1
  have c29290 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29291 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_1
  simp only [← c29289, ← c29290, ← c29291] at e_457_1
  have hr := e_457_1
  linear_combination hr

theorem publicBatchWrapper86_f5389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 11) = a (.wire 18 15) * a (.virt 3075) := by
  have c29292 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29293 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29294 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_2
  simp only [← c29292, ← c29293, ← c29294] at e_457_2
  have hr := e_457_2
  linear_combination hr

theorem publicBatchWrapper86_f5390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 15) = a (.wire 18 15) * a (.virt 3076) := by
  have c29295 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29296 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29297 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_3
  simp only [← c29295, ← c29296, ← c29297] at e_457_3
  have hr := e_457_3
  linear_combination hr

theorem publicBatchWrapper86_f5391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 19) = a (.wire 18 15) * a (.virt 3077) := by
  have c29298 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29299 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29300 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_4
  simp only [← c29298, ← c29299, ← c29300] at e_457_4
  have hr := e_457_4
  linear_combination hr

theorem publicBatchWrapper86_f5392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 23) = a (.wire 18 15) * a (.virt 3078) := by
  have c29301 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29302 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29303 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_5
  simp only [← c29301, ← c29302, ← c29303] at e_457_5
  have hr := e_457_5
  linear_combination hr

theorem publicBatchWrapper86_f5393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 27) = a (.wire 18 15) * a (.virt 3079) := by
  have c29304 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29305 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29306 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_6
  simp only [← c29304, ← c29305, ← c29306] at e_457_6
  have hr := e_457_6
  linear_combination hr

theorem publicBatchWrapper86_f5394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 31) = a (.wire 18 15) * a (.virt 3080) := by
  have c29307 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29308 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29309 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_7
  simp only [← c29307, ← c29308, ← c29309] at e_457_7
  have hr := e_457_7
  linear_combination hr

theorem publicBatchWrapper86_f5395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 35) = a (.wire 18 15) * a (.virt 3081) := by
  have c29310 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29311 := (publicBatchWrapper86_copies915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29312 := (publicBatchWrapper86_copies916 a h).1
  have e_457_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_8
  simp only [← c29310, ← c29311, ← c29312] at e_457_8
  have hr := e_457_8
  linear_combination hr

theorem publicBatchWrapper86_f5396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 39) = a (.wire 18 15) * a (.virt 3082) := by
  have c29313 := (publicBatchWrapper86_copies916 a h).2.1
  have c29314 := (publicBatchWrapper86_copies916 a h).2.2.1
  have c29315 := (publicBatchWrapper86_copies916 a h).2.2.2.1
  have e_457_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_9
  simp only [← c29313, ← c29314, ← c29315] at e_457_9
  have hr := e_457_9
  linear_combination hr

theorem publicBatchWrapper86_f5397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 43) = a (.wire 18 15) * a (.virt 3083) := by
  have c29316 := (publicBatchWrapper86_copies916 a h).2.2.2.2.1
  have c29317 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.1
  have c29318 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.1
  have e_457_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_10
  simp only [← c29316, ← c29317, ← c29318] at e_457_10
  have hr := e_457_10
  linear_combination hr

theorem publicBatchWrapper86_f5398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 47) = a (.wire 18 15) * a (.virt 3084) := by
  have c29319 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.1
  have c29320 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.1
  have c29321 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.1
  have e_457_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_11
  simp only [← c29319, ← c29320, ← c29321] at e_457_11
  have hr := e_457_11
  linear_combination hr

theorem publicBatchWrapper86_f5399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 51) = a (.wire 18 15) * a (.virt 3085) := by
  have c29322 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29323 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29324 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_12
  simp only [← c29322, ← c29323, ← c29324] at e_457_12
  have hr := e_457_12
  linear_combination hr

theorem publicBatchWrapper86_f5400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 55) = a (.wire 18 15) * a (.virt 3086) := by
  have c29325 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29326 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29327 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_13
  simp only [← c29325, ← c29326, ← c29327] at e_457_13
  have hr := e_457_13
  linear_combination hr

theorem publicBatchWrapper86_f5401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 59) = a (.wire 18 15) * a (.virt 3087) := by
  have c29328 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29329 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29330 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_14
  simp only [← c29328, ← c29329, ← c29330] at e_457_14
  have hr := e_457_14
  linear_combination hr

theorem publicBatchWrapper86_f5402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 63) = a (.wire 18 15) * a (.virt 3088) := by
  have c29331 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29332 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29333 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_15
  simp only [← c29331, ← c29332, ← c29333] at e_457_15
  have hr := e_457_15
  linear_combination hr

theorem publicBatchWrapper86_f5403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 67) = a (.wire 18 15) * a (.virt 3089) := by
  have c29334 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29335 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29336 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_16
  simp only [← c29334, ← c29335, ← c29336] at e_457_16
  have hr := e_457_16
  linear_combination hr

theorem publicBatchWrapper86_f5404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 71) = a (.wire 18 15) * a (.virt 3090) := by
  have c29337 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29338 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29339 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_17
  simp only [← c29337, ← c29338, ← c29339] at e_457_17
  have hr := e_457_17
  linear_combination hr

theorem publicBatchWrapper86_f5405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 75) = a (.wire 18 15) * a (.virt 3091) := by
  have c29340 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29341 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29342 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_457_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_18
  simp only [← c29340, ← c29341, ← c29342] at e_457_18
  have hr := e_457_18
  linear_combination hr

theorem publicBatchWrapper86_f5406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 457 79) = a (.wire 18 15) * a (.virt 3092) := by
  have c29343 := (publicBatchWrapper86_copies916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29344 := (publicBatchWrapper86_copies917 a h).1
  have c29345 := (publicBatchWrapper86_copies917 a h).2.1
  have e_457_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row457 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_457_19
  simp only [← c29343, ← c29344, ← c29345] at e_457_19
  have hr := e_457_19
  linear_combination hr

theorem publicBatchWrapper86_f5407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 3) = a (.wire 18 15) * a (.virt 3093) := by
  have c29346 := (publicBatchWrapper86_copies917 a h).2.2.1
  have c29347 := (publicBatchWrapper86_copies917 a h).2.2.2.1
  have c29348 := (publicBatchWrapper86_copies917 a h).2.2.2.2.1
  have e_458_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_0
  simp only [← c29346, ← c29347, ← c29348] at e_458_0
  have hr := e_458_0
  linear_combination hr

theorem publicBatchWrapper86_f5408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 7) = a (.wire 18 15) * a (.virt 3094) := by
  have c29349 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.1
  have c29350 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.1
  have c29351 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.1
  have e_458_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_1
  simp only [← c29349, ← c29350, ← c29351] at e_458_1
  have hr := e_458_1
  linear_combination hr

theorem publicBatchWrapper86_f5409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 11) = a (.wire 18 15) * a (.virt 3095) := by
  have c29352 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.1
  have c29353 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.1
  have c29354 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_458_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_2
  simp only [← c29352, ← c29353, ← c29354] at e_458_2
  have hr := e_458_2
  linear_combination hr

theorem publicBatchWrapper86_f5410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 15) = a (.wire 18 15) * a (.virt 3096) := by
  have c29355 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29356 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29357 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_3
  simp only [← c29355, ← c29356, ← c29357] at e_458_3
  have hr := e_458_3
  linear_combination hr

theorem publicBatchWrapper86_f5411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 19) = a (.wire 18 15) * a (.virt 3097) := by
  have c29358 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29359 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29360 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_4
  simp only [← c29358, ← c29359, ← c29360] at e_458_4
  have hr := e_458_4
  linear_combination hr

theorem publicBatchWrapper86_f5412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 23) = a (.wire 18 15) * a (.virt 3098) := by
  have c29361 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29362 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29363 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_5
  simp only [← c29361, ← c29362, ← c29363] at e_458_5
  have hr := e_458_5
  linear_combination hr

theorem publicBatchWrapper86_f5413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 27) = a (.wire 18 15) * a (.virt 3099) := by
  have c29364 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29365 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29366 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_6
  simp only [← c29364, ← c29365, ← c29366] at e_458_6
  have hr := e_458_6
  linear_combination hr

theorem publicBatchWrapper86_f5414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 31) = a (.wire 18 15) * a (.virt 3100) := by
  have c29367 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29368 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29369 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_7
  simp only [← c29367, ← c29368, ← c29369] at e_458_7
  have hr := e_458_7
  linear_combination hr

theorem publicBatchWrapper86_f5415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 35) = a (.wire 18 15) * a (.virt 3101) := by
  have c29370 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29371 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29372 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_8
  simp only [← c29370, ← c29371, ← c29372] at e_458_8
  have hr := e_458_8
  linear_combination hr

theorem publicBatchWrapper86_f5416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 39) = a (.wire 18 15) * a (.virt 3102) := by
  have c29373 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29374 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29375 := (publicBatchWrapper86_copies917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_458_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_9
  simp only [← c29373, ← c29374, ← c29375] at e_458_9
  have hr := e_458_9
  linear_combination hr

theorem publicBatchWrapper86_f5417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 43) = a (.wire 18 15) * a (.virt 3103) := by
  have c29376 := (publicBatchWrapper86_copies918 a h).1
  have c29377 := (publicBatchWrapper86_copies918 a h).2.1
  have c29378 := (publicBatchWrapper86_copies918 a h).2.2.1
  have e_458_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_10
  simp only [← c29376, ← c29377, ← c29378] at e_458_10
  have hr := e_458_10
  linear_combination hr

theorem publicBatchWrapper86_f5418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 47) = a (.wire 18 15) * a (.virt 3104) := by
  have c29379 := (publicBatchWrapper86_copies918 a h).2.2.2.1
  have c29380 := (publicBatchWrapper86_copies918 a h).2.2.2.2.1
  have c29381 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.1
  have e_458_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_11
  simp only [← c29379, ← c29380, ← c29381] at e_458_11
  have hr := e_458_11
  linear_combination hr

theorem publicBatchWrapper86_f5419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 51) = a (.wire 18 15) * a (.virt 3105) := by
  have c29382 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.1
  have c29383 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.1
  have c29384 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.1
  have e_458_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_12
  simp only [← c29382, ← c29383, ← c29384] at e_458_12
  have hr := e_458_12
  linear_combination hr

theorem publicBatchWrapper86_f5420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 55) = a (.wire 18 15) * a (.virt 3106) := by
  have c29385 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.1
  have c29386 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29387 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_13
  simp only [← c29385, ← c29386, ← c29387] at e_458_13
  have hr := e_458_13
  linear_combination hr

theorem publicBatchWrapper86_f5421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 59) = a (.wire 18 15) * a (.virt 3107) := by
  have c29388 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29389 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29390 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_14
  simp only [← c29388, ← c29389, ← c29390] at e_458_14
  have hr := e_458_14
  linear_combination hr

theorem publicBatchWrapper86_f5422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 63) = a (.wire 18 15) * a (.virt 3108) := by
  have c29391 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29392 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29393 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_15
  simp only [← c29391, ← c29392, ← c29393] at e_458_15
  have hr := e_458_15
  linear_combination hr

theorem publicBatchWrapper86_f5423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 67) = a (.wire 18 15) * a (.virt 3109) := by
  have c29394 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29395 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29396 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_16
  simp only [← c29394, ← c29395, ← c29396] at e_458_16
  have hr := e_458_16
  linear_combination hr

theorem publicBatchWrapper86_f5424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 71) = a (.wire 18 15) * a (.virt 3110) := by
  have c29397 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29398 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29399 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_17
  simp only [← c29397, ← c29398, ← c29399] at e_458_17
  have hr := e_458_17
  linear_combination hr

theorem publicBatchWrapper86_f5425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 75) = a (.wire 18 15) * a (.virt 3111) := by
  have c29400 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29401 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29402 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_18
  simp only [← c29400, ← c29401, ← c29402] at e_458_18
  have hr := e_458_18
  linear_combination hr

theorem publicBatchWrapper86_f5426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 458 79) = a (.wire 18 15) * a (.virt 3112) := by
  have c29403 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29404 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29405 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_458_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row458 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_458_19
  simp only [← c29403, ← c29404, ← c29405] at e_458_19
  have hr := e_458_19
  linear_combination hr

theorem publicBatchWrapper86_f5427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 3) = a (.wire 18 15) * a (.virt 3113) := by
  have c29406 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29407 := (publicBatchWrapper86_copies918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29408 := (publicBatchWrapper86_copies919 a h).1
  have e_459_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_0
  simp only [← c29406, ← c29407, ← c29408] at e_459_0
  have hr := e_459_0
  linear_combination hr

theorem publicBatchWrapper86_f5428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 7) = a (.wire 18 15) * a (.virt 3114) := by
  have c29409 := (publicBatchWrapper86_copies919 a h).2.1
  have c29410 := (publicBatchWrapper86_copies919 a h).2.2.1
  have c29411 := (publicBatchWrapper86_copies919 a h).2.2.2.1
  have e_459_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_1
  simp only [← c29409, ← c29410, ← c29411] at e_459_1
  have hr := e_459_1
  linear_combination hr

theorem publicBatchWrapper86_f5429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 11) = a (.wire 18 15) * a (.virt 3115) := by
  have c29412 := (publicBatchWrapper86_copies919 a h).2.2.2.2.1
  have c29413 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.1
  have c29414 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.1
  have e_459_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_2
  simp only [← c29412, ← c29413, ← c29414] at e_459_2
  have hr := e_459_2
  linear_combination hr

theorem publicBatchWrapper86_f5430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 15) = a (.wire 18 15) * a (.virt 3116) := by
  have c29415 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.1
  have c29416 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.1
  have c29417 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.1
  have e_459_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_3
  simp only [← c29415, ← c29416, ← c29417] at e_459_3
  have hr := e_459_3
  linear_combination hr

theorem publicBatchWrapper86_f5431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 19) = a (.wire 18 15) * a (.virt 3117) := by
  have c29418 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29419 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29420 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_4
  simp only [← c29418, ← c29419, ← c29420] at e_459_4
  have hr := e_459_4
  linear_combination hr

theorem publicBatchWrapper86_f5432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 23) = a (.wire 18 15) * a (.virt 3118) := by
  have c29421 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29422 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29423 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_5
  simp only [← c29421, ← c29422, ← c29423] at e_459_5
  have hr := e_459_5
  linear_combination hr

theorem publicBatchWrapper86_f5433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 27) = a (.wire 18 15) * a (.virt 3119) := by
  have c29424 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29425 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29426 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_6
  simp only [← c29424, ← c29425, ← c29426] at e_459_6
  have hr := e_459_6
  linear_combination hr

theorem publicBatchWrapper86_f5434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 31) = a (.wire 18 15) * a (.virt 3120) := by
  have c29427 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29428 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29429 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_7
  simp only [← c29427, ← c29428, ← c29429] at e_459_7
  have hr := e_459_7
  linear_combination hr

theorem publicBatchWrapper86_f5435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 35) = a (.wire 18 15) * a (.virt 3121) := by
  have c29430 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29431 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29432 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_8
  simp only [← c29430, ← c29431, ← c29432] at e_459_8
  have hr := e_459_8
  linear_combination hr

theorem publicBatchWrapper86_f5436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 39) = a (.wire 18 15) * a (.virt 3122) := by
  have c29433 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29434 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29435 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_9
  simp only [← c29433, ← c29434, ← c29435] at e_459_9
  have hr := e_459_9
  linear_combination hr

theorem publicBatchWrapper86_f5437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 43) = a (.wire 18 15) * a (.virt 3123) := by
  have c29436 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29437 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29438 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_10
  simp only [← c29436, ← c29437, ← c29438] at e_459_10
  have hr := e_459_10
  linear_combination hr

theorem publicBatchWrapper86_f5438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 47) = a (.wire 18 15) * a (.virt 3124) := by
  have c29439 := (publicBatchWrapper86_copies919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29440 := (publicBatchWrapper86_copies920 a h).1
  have c29441 := (publicBatchWrapper86_copies920 a h).2.1
  have e_459_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_11
  simp only [← c29439, ← c29440, ← c29441] at e_459_11
  have hr := e_459_11
  linear_combination hr

theorem publicBatchWrapper86_f5439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 51) = a (.wire 18 15) * a (.virt 3125) := by
  have c29442 := (publicBatchWrapper86_copies920 a h).2.2.1
  have c29443 := (publicBatchWrapper86_copies920 a h).2.2.2.1
  have c29444 := (publicBatchWrapper86_copies920 a h).2.2.2.2.1
  have e_459_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_12
  simp only [← c29442, ← c29443, ← c29444] at e_459_12
  have hr := e_459_12
  linear_combination hr

theorem publicBatchWrapper86_f5440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 55) = a (.wire 18 15) * a (.virt 3126) := by
  have c29445 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.1
  have c29446 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.1
  have c29447 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.1
  have e_459_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_13
  simp only [← c29445, ← c29446, ← c29447] at e_459_13
  have hr := e_459_13
  linear_combination hr

theorem publicBatchWrapper86_f5441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 59) = a (.wire 18 15) * a (.virt 3127) := by
  have c29448 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.1
  have c29449 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.1
  have c29450 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_459_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_14
  simp only [← c29448, ← c29449, ← c29450] at e_459_14
  have hr := e_459_14
  linear_combination hr

theorem publicBatchWrapper86_f5442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 63) = a (.wire 18 15) * a (.virt 3128) := by
  have c29451 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29452 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29453 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_15
  simp only [← c29451, ← c29452, ← c29453] at e_459_15
  have hr := e_459_15
  linear_combination hr

theorem publicBatchWrapper86_f5443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 67) = a (.wire 18 15) * a (.virt 3129) := by
  have c29454 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29455 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29456 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_16
  simp only [← c29454, ← c29455, ← c29456] at e_459_16
  have hr := e_459_16
  linear_combination hr

theorem publicBatchWrapper86_f5444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 71) = a (.wire 18 15) * a (.virt 3130) := by
  have c29457 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29458 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29459 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_17
  simp only [← c29457, ← c29458, ← c29459] at e_459_17
  have hr := e_459_17
  linear_combination hr

theorem publicBatchWrapper86_f5445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 75) = a (.wire 18 15) * a (.virt 3131) := by
  have c29460 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29461 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29462 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_18
  simp only [← c29460, ← c29461, ← c29462] at e_459_18
  have hr := e_459_18
  linear_combination hr

theorem publicBatchWrapper86_f5446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 459 79) = a (.wire 18 15) * a (.virt 3132) := by
  have c29463 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29464 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29465 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_459_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row459 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_459_19
  simp only [← c29463, ← c29464, ← c29465] at e_459_19
  have hr := e_459_19
  linear_combination hr

theorem publicBatchWrapper86_f5447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 3) = a (.wire 18 15) * a (.virt 3133) := by
  have c29466 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29467 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29468 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_0
  simp only [← c29466, ← c29467, ← c29468] at e_460_0
  have hr := e_460_0
  linear_combination hr

theorem publicBatchWrapper86_f5448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 7) = a (.wire 18 15) * a (.virt 3134) := by
  have c29469 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29470 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29471 := (publicBatchWrapper86_copies920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_460_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_1
  simp only [← c29469, ← c29470, ← c29471] at e_460_1
  have hr := e_460_1
  linear_combination hr

theorem publicBatchWrapper86_f5449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 11) = a (.wire 18 15) * a (.virt 3135) := by
  have c29472 := (publicBatchWrapper86_copies921 a h).1
  have c29473 := (publicBatchWrapper86_copies921 a h).2.1
  have c29474 := (publicBatchWrapper86_copies921 a h).2.2.1
  have e_460_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_2
  simp only [← c29472, ← c29473, ← c29474] at e_460_2
  have hr := e_460_2
  linear_combination hr

theorem publicBatchWrapper86_f5450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 15) = a (.wire 18 15) * a (.virt 3136) := by
  have c29475 := (publicBatchWrapper86_copies921 a h).2.2.2.1
  have c29476 := (publicBatchWrapper86_copies921 a h).2.2.2.2.1
  have c29477 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.1
  have e_460_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_3
  simp only [← c29475, ← c29476, ← c29477] at e_460_3
  have hr := e_460_3
  linear_combination hr

theorem publicBatchWrapper86_f5451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 19) = a (.wire 18 15) * a (.virt 3137) := by
  have c29478 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.1
  have c29479 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.1
  have c29480 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.1
  have e_460_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_4
  simp only [← c29478, ← c29479, ← c29480] at e_460_4
  have hr := e_460_4
  linear_combination hr

theorem publicBatchWrapper86_f5452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 23) = a (.wire 18 15) * a (.virt 3138) := by
  have c29481 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.1
  have c29482 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29483 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_5
  simp only [← c29481, ← c29482, ← c29483] at e_460_5
  have hr := e_460_5
  linear_combination hr

theorem publicBatchWrapper86_f5453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 27) = a (.wire 18 15) * a (.virt 3139) := by
  have c29484 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29485 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29486 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_6
  simp only [← c29484, ← c29485, ← c29486] at e_460_6
  have hr := e_460_6
  linear_combination hr

theorem publicBatchWrapper86_f5454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 31) = a (.wire 18 15) * a (.virt 3140) := by
  have c29487 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29488 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29489 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_7
  simp only [← c29487, ← c29488, ← c29489] at e_460_7
  have hr := e_460_7
  linear_combination hr

theorem publicBatchWrapper86_f5455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 35) = a (.wire 18 15) * a (.virt 3141) := by
  have c29490 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29491 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29492 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_8
  simp only [← c29490, ← c29491, ← c29492] at e_460_8
  have hr := e_460_8
  linear_combination hr

theorem publicBatchWrapper86_f5456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 39) = a (.wire 18 15) * a (.virt 3142) := by
  have c29493 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29494 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29495 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_9
  simp only [← c29493, ← c29494, ← c29495] at e_460_9
  have hr := e_460_9
  linear_combination hr

theorem publicBatchWrapper86_f5457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 43) = a (.wire 18 15) * a (.virt 3143) := by
  have c29496 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29497 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29498 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_10
  simp only [← c29496, ← c29497, ← c29498] at e_460_10
  have hr := e_460_10
  linear_combination hr

theorem publicBatchWrapper86_f5458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 47) = a (.wire 18 15) * a (.virt 3144) := by
  have c29499 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29500 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29501 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_11
  simp only [← c29499, ← c29500, ← c29501] at e_460_11
  have hr := e_460_11
  linear_combination hr

theorem publicBatchWrapper86_f5459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 51) = a (.wire 18 15) * a (.virt 3145) := by
  have c29502 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29503 := (publicBatchWrapper86_copies921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29504 := (publicBatchWrapper86_copies922 a h).1
  have e_460_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_12
  simp only [← c29502, ← c29503, ← c29504] at e_460_12
  have hr := e_460_12
  linear_combination hr

theorem publicBatchWrapper86_f5460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 55) = a (.wire 18 15) * a (.virt 3146) := by
  have c29505 := (publicBatchWrapper86_copies922 a h).2.1
  have c29506 := (publicBatchWrapper86_copies922 a h).2.2.1
  have c29507 := (publicBatchWrapper86_copies922 a h).2.2.2.1
  have e_460_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_13
  simp only [← c29505, ← c29506, ← c29507] at e_460_13
  have hr := e_460_13
  linear_combination hr

theorem publicBatchWrapper86_f5461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 59) = a (.wire 18 15) * a (.virt 3147) := by
  have c29508 := (publicBatchWrapper86_copies922 a h).2.2.2.2.1
  have c29509 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.1
  have c29510 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.1
  have e_460_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_14
  simp only [← c29508, ← c29509, ← c29510] at e_460_14
  have hr := e_460_14
  linear_combination hr

theorem publicBatchWrapper86_f5462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 63) = a (.wire 18 15) * a (.virt 3148) := by
  have c29511 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.1
  have c29512 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.1
  have c29513 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.1
  have e_460_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_15
  simp only [← c29511, ← c29512, ← c29513] at e_460_15
  have hr := e_460_15
  linear_combination hr

theorem publicBatchWrapper86_f5463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 67) = a (.wire 18 15) * a (.virt 3149) := by
  have c29514 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29515 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29516 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_16
  simp only [← c29514, ← c29515, ← c29516] at e_460_16
  have hr := e_460_16
  linear_combination hr

theorem publicBatchWrapper86_f5464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 71) = a (.wire 18 15) * a (.virt 3150) := by
  have c29517 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29518 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29519 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_17
  simp only [← c29517, ← c29518, ← c29519] at e_460_17
  have hr := e_460_17
  linear_combination hr

theorem publicBatchWrapper86_f5465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 75) = a (.wire 18 15) * a (.virt 3151) := by
  have c29520 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29521 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29522 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_18
  simp only [← c29520, ← c29521, ← c29522] at e_460_18
  have hr := e_460_18
  linear_combination hr

theorem publicBatchWrapper86_f5466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 460 79) = a (.wire 18 15) * a (.virt 3152) := by
  have c29523 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29524 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29525 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_460_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row460 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_460_19
  simp only [← c29523, ← c29524, ← c29525] at e_460_19
  have hr := e_460_19
  linear_combination hr

theorem publicBatchWrapper86_f5467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 3) = a (.wire 18 15) * a (.virt 3153) := by
  have c29526 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29527 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29528 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_0
  simp only [← c29526, ← c29527, ← c29528] at e_461_0
  have hr := e_461_0
  linear_combination hr

theorem publicBatchWrapper86_f5468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 7) = a (.wire 18 15) * a (.virt 3154) := by
  have c29529 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29530 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29531 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_1
  simp only [← c29529, ← c29530, ← c29531] at e_461_1
  have hr := e_461_1
  linear_combination hr

theorem publicBatchWrapper86_f5469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 11) = a (.wire 18 15) * a (.virt 3155) := by
  have c29532 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29533 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29534 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_2
  simp only [← c29532, ← c29533, ← c29534] at e_461_2
  have hr := e_461_2
  linear_combination hr

theorem publicBatchWrapper86_f5470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 15) = a (.wire 18 15) * a (.virt 3156) := by
  have c29535 := (publicBatchWrapper86_copies922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29536 := (publicBatchWrapper86_copies923 a h).1
  have c29537 := (publicBatchWrapper86_copies923 a h).2.1
  have e_461_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_3
  simp only [← c29535, ← c29536, ← c29537] at e_461_3
  have hr := e_461_3
  linear_combination hr

theorem publicBatchWrapper86_f5471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 19) = a (.wire 18 15) * a (.virt 3157) := by
  have c29538 := (publicBatchWrapper86_copies923 a h).2.2.1
  have c29539 := (publicBatchWrapper86_copies923 a h).2.2.2.1
  have c29540 := (publicBatchWrapper86_copies923 a h).2.2.2.2.1
  have e_461_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_4
  simp only [← c29538, ← c29539, ← c29540] at e_461_4
  have hr := e_461_4
  linear_combination hr

theorem publicBatchWrapper86_f5472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 23) = a (.wire 18 15) * a (.virt 3158) := by
  have c29541 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.1
  have c29542 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.1
  have c29543 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.1
  have e_461_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_5
  simp only [← c29541, ← c29542, ← c29543] at e_461_5
  have hr := e_461_5
  linear_combination hr

theorem publicBatchWrapper86_f5473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 27) = a (.wire 18 15) * a (.virt 3159) := by
  have c29544 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.1
  have c29545 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.1
  have c29546 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_461_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_6
  simp only [← c29544, ← c29545, ← c29546] at e_461_6
  have hr := e_461_6
  linear_combination hr

theorem publicBatchWrapper86_f5474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 31) = a (.wire 18 15) * a (.virt 3160) := by
  have c29547 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29548 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29549 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_7
  simp only [← c29547, ← c29548, ← c29549] at e_461_7
  have hr := e_461_7
  linear_combination hr

theorem publicBatchWrapper86_f5475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 35) = a (.wire 18 15) * a (.virt 3161) := by
  have c29550 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29551 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29552 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_8
  simp only [← c29550, ← c29551, ← c29552] at e_461_8
  have hr := e_461_8
  linear_combination hr

theorem publicBatchWrapper86_f5476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 39) = a (.wire 18 15) * a (.virt 3162) := by
  have c29553 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29554 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29555 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_9
  simp only [← c29553, ← c29554, ← c29555] at e_461_9
  have hr := e_461_9
  linear_combination hr

theorem publicBatchWrapper86_f5477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 43) = a (.wire 18 15) * a (.virt 3163) := by
  have c29556 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29557 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29558 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_10
  simp only [← c29556, ← c29557, ← c29558] at e_461_10
  have hr := e_461_10
  linear_combination hr

theorem publicBatchWrapper86_f5478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 47) = a (.wire 18 15) * a (.virt 3164) := by
  have c29559 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29560 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29561 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_11
  simp only [← c29559, ← c29560, ← c29561] at e_461_11
  have hr := e_461_11
  linear_combination hr

theorem publicBatchWrapper86_f5479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 51) = a (.wire 18 15) * a (.virt 3165) := by
  have c29562 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29563 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29564 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_12
  simp only [← c29562, ← c29563, ← c29564] at e_461_12
  have hr := e_461_12
  linear_combination hr

theorem publicBatchWrapper86_f5480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 55) = a (.wire 18 15) * a (.virt 3166) := by
  have c29565 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29566 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29567 := (publicBatchWrapper86_copies923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_461_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_13
  simp only [← c29565, ← c29566, ← c29567] at e_461_13
  have hr := e_461_13
  linear_combination hr

theorem publicBatchWrapper86_f5481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 59) = a (.wire 18 15) * a (.virt 3167) := by
  have c29568 := (publicBatchWrapper86_copies924 a h).1
  have c29569 := (publicBatchWrapper86_copies924 a h).2.1
  have c29570 := (publicBatchWrapper86_copies924 a h).2.2.1
  have e_461_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_14
  simp only [← c29568, ← c29569, ← c29570] at e_461_14
  have hr := e_461_14
  linear_combination hr

theorem publicBatchWrapper86_f5482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 63) = a (.wire 18 15) * a (.virt 3168) := by
  have c29571 := (publicBatchWrapper86_copies924 a h).2.2.2.1
  have c29572 := (publicBatchWrapper86_copies924 a h).2.2.2.2.1
  have c29573 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.1
  have e_461_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_15
  simp only [← c29571, ← c29572, ← c29573] at e_461_15
  have hr := e_461_15
  linear_combination hr

theorem publicBatchWrapper86_f5483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 67) = a (.wire 18 15) * a (.virt 3169) := by
  have c29574 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.1
  have c29575 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.1
  have c29576 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.1
  have e_461_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_16
  simp only [← c29574, ← c29575, ← c29576] at e_461_16
  have hr := e_461_16
  linear_combination hr

theorem publicBatchWrapper86_f5484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 71) = a (.wire 18 51) * a (.virt 3210) := by
  have c29577 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.1
  have c29578 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29579 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_17
  simp only [← c29577, ← c29578, ← c29579] at e_461_17
  have hr := e_461_17
  linear_combination hr

theorem publicBatchWrapper86_f5485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 75) = a (.wire 18 51) * a (.virt 3211) := by
  have c29580 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29581 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29582 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_18
  simp only [← c29580, ← c29581, ← c29582] at e_461_18
  have hr := e_461_18
  linear_combination hr

theorem publicBatchWrapper86_f5486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 461 79) = a (.wire 18 51) * a (.virt 3212) := by
  have c29583 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29584 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29585 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_461_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row461 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_461_19
  simp only [← c29583, ← c29584, ← c29585] at e_461_19
  have hr := e_461_19
  linear_combination hr

theorem publicBatchWrapper86_f5487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 3) = a (.wire 18 51) * a (.virt 3213) := by
  have c29586 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29587 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29588 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_0
  simp only [← c29586, ← c29587, ← c29588] at e_462_0
  have hr := e_462_0
  linear_combination hr

theorem publicBatchWrapper86_f5488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 7) = a (.wire 18 51) * a (.virt 3214) := by
  have c29589 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29590 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29591 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_1
  simp only [← c29589, ← c29590, ← c29591] at e_462_1
  have hr := e_462_1
  linear_combination hr

theorem publicBatchWrapper86_f5489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 11) = a (.wire 18 51) * a (.virt 3215) := by
  have c29592 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29593 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29594 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_2
  simp only [← c29592, ← c29593, ← c29594] at e_462_2
  have hr := e_462_2
  linear_combination hr

theorem publicBatchWrapper86_f5490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 15) = a (.wire 18 51) * a (.virt 3216) := by
  have c29595 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29596 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29597 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_3
  simp only [← c29595, ← c29596, ← c29597] at e_462_3
  have hr := e_462_3
  linear_combination hr

theorem publicBatchWrapper86_f5491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 19) = a (.wire 18 51) * a (.virt 3217) := by
  have c29598 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29599 := (publicBatchWrapper86_copies924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29600 := (publicBatchWrapper86_copies925 a h).1
  have e_462_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_4
  simp only [← c29598, ← c29599, ← c29600] at e_462_4
  have hr := e_462_4
  linear_combination hr

theorem publicBatchWrapper86_f5492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 23) = a (.wire 18 51) * a (.virt 3218) := by
  have c29601 := (publicBatchWrapper86_copies925 a h).2.1
  have c29602 := (publicBatchWrapper86_copies925 a h).2.2.1
  have c29603 := (publicBatchWrapper86_copies925 a h).2.2.2.1
  have e_462_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_5
  simp only [← c29601, ← c29602, ← c29603] at e_462_5
  have hr := e_462_5
  linear_combination hr

theorem publicBatchWrapper86_f5493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 27) = a (.wire 18 51) * a (.virt 3219) := by
  have c29604 := (publicBatchWrapper86_copies925 a h).2.2.2.2.1
  have c29605 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.1
  have c29606 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.1
  have e_462_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_6
  simp only [← c29604, ← c29605, ← c29606] at e_462_6
  have hr := e_462_6
  linear_combination hr

theorem publicBatchWrapper86_f5494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 31) = a (.wire 18 51) * a (.virt 3220) := by
  have c29607 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.1
  have c29608 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.1
  have c29609 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.1
  have e_462_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_7
  simp only [← c29607, ← c29608, ← c29609] at e_462_7
  have hr := e_462_7
  linear_combination hr

theorem publicBatchWrapper86_f5495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 35) = a (.wire 18 51) * a (.virt 3221) := by
  have c29610 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29611 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29612 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_8
  simp only [← c29610, ← c29611, ← c29612] at e_462_8
  have hr := e_462_8
  linear_combination hr

theorem publicBatchWrapper86_f5496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 39) = a (.wire 18 51) * a (.virt 3222) := by
  have c29613 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29614 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29615 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_9
  simp only [← c29613, ← c29614, ← c29615] at e_462_9
  have hr := e_462_9
  linear_combination hr

theorem publicBatchWrapper86_f5497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 43) = a (.wire 18 51) * a (.virt 3223) := by
  have c29616 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29617 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29618 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_10
  simp only [← c29616, ← c29617, ← c29618] at e_462_10
  have hr := e_462_10
  linear_combination hr

theorem publicBatchWrapper86_f5498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 47) = a (.wire 18 51) * a (.virt 3224) := by
  have c29619 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29620 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29621 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_11
  simp only [← c29619, ← c29620, ← c29621] at e_462_11
  have hr := e_462_11
  linear_combination hr

theorem publicBatchWrapper86_f5499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 51) = a (.wire 18 51) * a (.virt 3225) := by
  have c29622 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29623 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29624 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_12
  simp only [← c29622, ← c29623, ← c29624] at e_462_12
  have hr := e_462_12
  linear_combination hr

theorem publicBatchWrapper86_f5500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 55) = a (.wire 18 51) * a (.virt 3226) := by
  have c29625 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29626 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29627 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_13
  simp only [← c29625, ← c29626, ← c29627] at e_462_13
  have hr := e_462_13
  linear_combination hr

theorem publicBatchWrapper86_f5501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 59) = a (.wire 18 51) * a (.virt 3227) := by
  have c29628 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29629 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29630 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_14
  simp only [← c29628, ← c29629, ← c29630] at e_462_14
  have hr := e_462_14
  linear_combination hr

theorem publicBatchWrapper86_f5502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 63) = a (.wire 18 51) * a (.virt 3228) := by
  have c29631 := (publicBatchWrapper86_copies925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29632 := (publicBatchWrapper86_copies926 a h).1
  have c29633 := (publicBatchWrapper86_copies926 a h).2.1
  have e_462_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_15
  simp only [← c29631, ← c29632, ← c29633] at e_462_15
  have hr := e_462_15
  linear_combination hr

theorem publicBatchWrapper86_f5503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 67) = a (.wire 18 51) * a (.virt 3229) := by
  have c29634 := (publicBatchWrapper86_copies926 a h).2.2.1
  have c29635 := (publicBatchWrapper86_copies926 a h).2.2.2.1
  have c29636 := (publicBatchWrapper86_copies926 a h).2.2.2.2.1
  have e_462_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_16
  simp only [← c29634, ← c29635, ← c29636] at e_462_16
  have hr := e_462_16
  linear_combination hr

theorem publicBatchWrapper86_f5504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 71) = a (.wire 18 51) * a (.virt 3230) := by
  have c29637 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.1
  have c29638 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.1
  have c29639 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.1
  have e_462_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_17
  simp only [← c29637, ← c29638, ← c29639] at e_462_17
  have hr := e_462_17
  linear_combination hr

theorem publicBatchWrapper86_f5505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 75) = a (.wire 18 51) * a (.virt 3231) := by
  have c29640 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.1
  have c29641 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.1
  have c29642 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_462_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_18
  simp only [← c29640, ← c29641, ← c29642] at e_462_18
  have hr := e_462_18
  linear_combination hr

theorem publicBatchWrapper86_f5506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 462 79) = a (.wire 18 51) * a (.virt 3232) := by
  have c29643 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29644 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29645 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_462_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row462 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_462_19
  simp only [← c29643, ← c29644, ← c29645] at e_462_19
  have hr := e_462_19
  linear_combination hr

theorem publicBatchWrapper86_f5507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 3) = a (.wire 18 51) * a (.virt 3233) := by
  have c29646 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29647 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29648 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_0
  simp only [← c29646, ← c29647, ← c29648] at e_463_0
  have hr := e_463_0
  linear_combination hr

theorem publicBatchWrapper86_f5508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 7) = a (.wire 18 51) * a (.virt 3234) := by
  have c29649 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29650 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29651 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_1
  simp only [← c29649, ← c29650, ← c29651] at e_463_1
  have hr := e_463_1
  linear_combination hr

theorem publicBatchWrapper86_f5509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 11) = a (.wire 18 51) * a (.virt 3235) := by
  have c29652 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29653 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29654 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_2
  simp only [← c29652, ← c29653, ← c29654] at e_463_2
  have hr := e_463_2
  linear_combination hr

theorem publicBatchWrapper86_f5510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 15) = a (.wire 18 51) * a (.virt 3236) := by
  have c29655 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29656 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29657 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_3
  simp only [← c29655, ← c29656, ← c29657] at e_463_3
  have hr := e_463_3
  linear_combination hr

theorem publicBatchWrapper86_f5511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 19) = a (.wire 18 51) * a (.virt 3237) := by
  have c29658 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29659 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29660 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_4
  simp only [← c29658, ← c29659, ← c29660] at e_463_4
  have hr := e_463_4
  linear_combination hr

theorem publicBatchWrapper86_f5512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 23) = a (.wire 18 51) * a (.virt 3238) := by
  have c29661 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29662 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29663 := (publicBatchWrapper86_copies926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_463_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_5
  simp only [← c29661, ← c29662, ← c29663] at e_463_5
  have hr := e_463_5
  linear_combination hr

theorem publicBatchWrapper86_f5513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 27) = a (.wire 18 51) * a (.virt 3239) := by
  have c29664 := (publicBatchWrapper86_copies927 a h).1
  have c29665 := (publicBatchWrapper86_copies927 a h).2.1
  have c29666 := (publicBatchWrapper86_copies927 a h).2.2.1
  have e_463_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_6
  simp only [← c29664, ← c29665, ← c29666] at e_463_6
  have hr := e_463_6
  linear_combination hr

theorem publicBatchWrapper86_f5514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 31) = a (.wire 18 51) * a (.virt 3240) := by
  have c29667 := (publicBatchWrapper86_copies927 a h).2.2.2.1
  have c29668 := (publicBatchWrapper86_copies927 a h).2.2.2.2.1
  have c29669 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.1
  have e_463_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_7
  simp only [← c29667, ← c29668, ← c29669] at e_463_7
  have hr := e_463_7
  linear_combination hr

theorem publicBatchWrapper86_f5515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 35) = a (.wire 18 51) * a (.virt 3241) := by
  have c29670 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.1
  have c29671 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.1
  have c29672 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.1
  have e_463_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_8
  simp only [← c29670, ← c29671, ← c29672] at e_463_8
  have hr := e_463_8
  linear_combination hr

theorem publicBatchWrapper86_f5516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 39) = a (.wire 18 51) * a (.virt 3242) := by
  have c29673 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.1
  have c29674 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29675 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_9
  simp only [← c29673, ← c29674, ← c29675] at e_463_9
  have hr := e_463_9
  linear_combination hr

theorem publicBatchWrapper86_f5517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 43) = a (.wire 18 51) * a (.virt 3243) := by
  have c29676 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29677 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29678 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_10
  simp only [← c29676, ← c29677, ← c29678] at e_463_10
  have hr := e_463_10
  linear_combination hr

theorem publicBatchWrapper86_f5518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 47) = a (.wire 18 51) * a (.virt 3244) := by
  have c29679 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29680 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29681 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_11
  simp only [← c29679, ← c29680, ← c29681] at e_463_11
  have hr := e_463_11
  linear_combination hr

theorem publicBatchWrapper86_f5519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 51) = a (.wire 18 51) * a (.virt 3245) := by
  have c29682 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29683 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29684 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_12
  simp only [← c29682, ← c29683, ← c29684] at e_463_12
  have hr := e_463_12
  linear_combination hr

theorem publicBatchWrapper86_f5520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 55) = a (.wire 18 51) * a (.virt 3246) := by
  have c29685 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29686 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29687 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_13
  simp only [← c29685, ← c29686, ← c29687] at e_463_13
  have hr := e_463_13
  linear_combination hr

theorem publicBatchWrapper86_f5521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 59) = a (.wire 18 51) * a (.virt 3247) := by
  have c29688 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29689 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29690 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_14
  simp only [← c29688, ← c29689, ← c29690] at e_463_14
  have hr := e_463_14
  linear_combination hr

theorem publicBatchWrapper86_f5522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 63) = a (.wire 18 51) * a (.virt 3248) := by
  have c29691 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29692 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29693 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_463_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_15
  simp only [← c29691, ← c29692, ← c29693] at e_463_15
  have hr := e_463_15
  linear_combination hr

theorem publicBatchWrapper86_f5523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 67) = a (.wire 18 51) * a (.virt 3249) := by
  have c29694 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29695 := (publicBatchWrapper86_copies927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29696 := (publicBatchWrapper86_copies928 a h).1
  have e_463_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_16
  simp only [← c29694, ← c29695, ← c29696] at e_463_16
  have hr := e_463_16
  linear_combination hr

theorem publicBatchWrapper86_f5524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 71) = a (.wire 18 51) * a (.virt 3250) := by
  have c29697 := (publicBatchWrapper86_copies928 a h).2.1
  have c29698 := (publicBatchWrapper86_copies928 a h).2.2.1
  have c29699 := (publicBatchWrapper86_copies928 a h).2.2.2.1
  have e_463_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_17
  simp only [← c29697, ← c29698, ← c29699] at e_463_17
  have hr := e_463_17
  linear_combination hr

theorem publicBatchWrapper86_f5525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 75) = a (.wire 18 51) * a (.virt 3251) := by
  have c29700 := (publicBatchWrapper86_copies928 a h).2.2.2.2.1
  have c29701 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.1
  have c29702 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.1
  have e_463_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_18
  simp only [← c29700, ← c29701, ← c29702] at e_463_18
  have hr := e_463_18
  linear_combination hr

theorem publicBatchWrapper86_f5526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 463 79) = a (.wire 18 51) * a (.virt 3252) := by
  have c29703 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.1
  have c29704 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.1
  have c29705 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.1
  have e_463_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row463 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_463_19
  simp only [← c29703, ← c29704, ← c29705] at e_463_19
  have hr := e_463_19
  linear_combination hr

theorem publicBatchWrapper86_f5527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 3) = a (.wire 18 51) * a (.virt 3253) := by
  have c29706 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29707 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29708 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_0
  simp only [← c29706, ← c29707, ← c29708] at e_464_0
  have hr := e_464_0
  linear_combination hr

theorem publicBatchWrapper86_f5528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 7) = a (.wire 18 51) * a (.virt 3254) := by
  have c29709 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29710 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29711 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_1
  simp only [← c29709, ← c29710, ← c29711] at e_464_1
  have hr := e_464_1
  linear_combination hr

theorem publicBatchWrapper86_f5529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 11) = a (.wire 18 51) * a (.virt 3255) := by
  have c29712 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29713 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29714 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_2
  simp only [← c29712, ← c29713, ← c29714] at e_464_2
  have hr := e_464_2
  linear_combination hr

theorem publicBatchWrapper86_f5530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 15) = a (.wire 18 51) * a (.virt 3256) := by
  have c29715 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29716 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29717 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_3
  simp only [← c29715, ← c29716, ← c29717] at e_464_3
  have hr := e_464_3
  linear_combination hr

theorem publicBatchWrapper86_f5531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 19) = a (.wire 18 51) * a (.virt 3257) := by
  have c29718 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29719 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29720 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_4
  simp only [← c29718, ← c29719, ← c29720] at e_464_4
  have hr := e_464_4
  linear_combination hr

theorem publicBatchWrapper86_f5532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 23) = a (.wire 18 51) * a (.virt 3258) := by
  have c29721 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29722 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29723 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_5
  simp only [← c29721, ← c29722, ← c29723] at e_464_5
  have hr := e_464_5
  linear_combination hr

theorem publicBatchWrapper86_f5533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 27) = a (.wire 18 51) * a (.virt 3259) := by
  have c29724 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29725 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29726 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_6
  simp only [← c29724, ← c29725, ← c29726] at e_464_6
  have hr := e_464_6
  linear_combination hr

theorem publicBatchWrapper86_f5534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 31) = a (.wire 18 51) * a (.virt 3260) := by
  have c29727 := (publicBatchWrapper86_copies928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29728 := (publicBatchWrapper86_copies929 a h).1
  have c29729 := (publicBatchWrapper86_copies929 a h).2.1
  have e_464_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_7
  simp only [← c29727, ← c29728, ← c29729] at e_464_7
  have hr := e_464_7
  linear_combination hr

theorem publicBatchWrapper86_f5535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 35) = a (.wire 18 51) * a (.virt 3261) := by
  have c29730 := (publicBatchWrapper86_copies929 a h).2.2.1
  have c29731 := (publicBatchWrapper86_copies929 a h).2.2.2.1
  have c29732 := (publicBatchWrapper86_copies929 a h).2.2.2.2.1
  have e_464_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_8
  simp only [← c29730, ← c29731, ← c29732] at e_464_8
  have hr := e_464_8
  linear_combination hr

theorem publicBatchWrapper86_f5536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 39) = a (.wire 18 51) * a (.virt 3262) := by
  have c29733 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.1
  have c29734 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.1
  have c29735 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.1
  have e_464_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_9
  simp only [← c29733, ← c29734, ← c29735] at e_464_9
  have hr := e_464_9
  linear_combination hr

theorem publicBatchWrapper86_f5537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 43) = a (.wire 18 51) * a (.virt 3263) := by
  have c29736 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.1
  have c29737 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.1
  have c29738 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_464_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_10
  simp only [← c29736, ← c29737, ← c29738] at e_464_10
  have hr := e_464_10
  linear_combination hr

theorem publicBatchWrapper86_f5538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 47) = a (.wire 18 51) * a (.virt 3264) := by
  have c29739 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29740 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29741 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_11
  simp only [← c29739, ← c29740, ← c29741] at e_464_11
  have hr := e_464_11
  linear_combination hr

theorem publicBatchWrapper86_f5539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 51) = a (.wire 18 51) * a (.virt 3265) := by
  have c29742 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29743 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29744 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_12
  simp only [← c29742, ← c29743, ← c29744] at e_464_12
  have hr := e_464_12
  linear_combination hr

theorem publicBatchWrapper86_f5540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 55) = a (.wire 18 51) * a (.virt 3266) := by
  have c29745 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29746 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29747 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_13
  simp only [← c29745, ← c29746, ← c29747] at e_464_13
  have hr := e_464_13
  linear_combination hr

theorem publicBatchWrapper86_f5541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 59) = a (.wire 18 51) * a (.virt 3267) := by
  have c29748 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29749 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29750 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_14
  simp only [← c29748, ← c29749, ← c29750] at e_464_14
  have hr := e_464_14
  linear_combination hr

theorem publicBatchWrapper86_f5542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 63) = a (.wire 18 51) * a (.virt 3268) := by
  have c29751 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29752 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29753 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_15
  simp only [← c29751, ← c29752, ← c29753] at e_464_15
  have hr := e_464_15
  linear_combination hr

theorem publicBatchWrapper86_f5543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 67) = a (.wire 18 51) * a (.virt 3269) := by
  have c29754 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29755 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29756 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_464_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_16
  simp only [← c29754, ← c29755, ← c29756] at e_464_16
  have hr := e_464_16
  linear_combination hr

theorem publicBatchWrapper86_f5544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 71) = a (.wire 18 51) * a (.virt 3270) := by
  have c29757 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29758 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29759 := (publicBatchWrapper86_copies929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_464_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_17
  simp only [← c29757, ← c29758, ← c29759] at e_464_17
  have hr := e_464_17
  linear_combination hr

theorem publicBatchWrapper86_f5545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 75) = a (.wire 18 51) * a (.virt 3271) := by
  have c29760 := (publicBatchWrapper86_copies930 a h).1
  have c29761 := (publicBatchWrapper86_copies930 a h).2.1
  have c29762 := (publicBatchWrapper86_copies930 a h).2.2.1
  have e_464_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_18
  simp only [← c29760, ← c29761, ← c29762] at e_464_18
  have hr := e_464_18
  linear_combination hr

theorem publicBatchWrapper86_f5546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 464 79) = a (.wire 18 51) * a (.virt 3272) := by
  have c29763 := (publicBatchWrapper86_copies930 a h).2.2.2.1
  have c29764 := (publicBatchWrapper86_copies930 a h).2.2.2.2.1
  have c29765 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.1
  have e_464_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row464 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_464_19
  simp only [← c29763, ← c29764, ← c29765] at e_464_19
  have hr := e_464_19
  linear_combination hr

theorem publicBatchWrapper86_f5547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 3) = a (.wire 18 51) * a (.virt 3273) := by
  have c29766 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.1
  have c29767 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.1
  have c29768 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.1
  have e_465_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_0
  simp only [← c29766, ← c29767, ← c29768] at e_465_0
  have hr := e_465_0
  linear_combination hr

theorem publicBatchWrapper86_f5548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 7) = a (.wire 18 51) * a (.virt 3274) := by
  have c29769 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.1
  have c29770 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29771 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_1
  simp only [← c29769, ← c29770, ← c29771] at e_465_1
  have hr := e_465_1
  linear_combination hr

theorem publicBatchWrapper86_f5549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 11) = a (.wire 18 51) * a (.virt 3275) := by
  have c29772 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29773 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29774 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_2
  simp only [← c29772, ← c29773, ← c29774] at e_465_2
  have hr := e_465_2
  linear_combination hr

theorem publicBatchWrapper86_f5550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 15) = a (.wire 18 51) * a (.virt 3276) := by
  have c29775 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29776 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29777 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_3
  simp only [← c29775, ← c29776, ← c29777] at e_465_3
  have hr := e_465_3
  linear_combination hr

theorem publicBatchWrapper86_f5551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 19) = a (.wire 18 51) * a (.virt 3277) := by
  have c29778 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29779 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29780 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_4
  simp only [← c29778, ← c29779, ← c29780] at e_465_4
  have hr := e_465_4
  linear_combination hr

theorem publicBatchWrapper86_f5552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 23) = a (.wire 18 51) * a (.virt 3278) := by
  have c29781 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29782 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29783 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_5
  simp only [← c29781, ← c29782, ← c29783] at e_465_5
  have hr := e_465_5
  linear_combination hr

theorem publicBatchWrapper86_f5553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 27) = a (.wire 18 51) * a (.virt 3279) := by
  have c29784 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29785 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29786 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_6
  simp only [← c29784, ← c29785, ← c29786] at e_465_6
  have hr := e_465_6
  linear_combination hr

theorem publicBatchWrapper86_f5554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 31) = a (.wire 18 51) * a (.virt 3280) := by
  have c29787 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29788 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29789 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_7
  simp only [← c29787, ← c29788, ← c29789] at e_465_7
  have hr := e_465_7
  linear_combination hr

theorem publicBatchWrapper86_f5555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 35) = a (.wire 18 51) * a (.virt 3281) := by
  have c29790 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29791 := (publicBatchWrapper86_copies930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29792 := (publicBatchWrapper86_copies931 a h).1
  have e_465_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_8
  simp only [← c29790, ← c29791, ← c29792] at e_465_8
  have hr := e_465_8
  linear_combination hr

theorem publicBatchWrapper86_f5556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 39) = a (.wire 18 51) * a (.virt 3282) := by
  have c29793 := (publicBatchWrapper86_copies931 a h).2.1
  have c29794 := (publicBatchWrapper86_copies931 a h).2.2.1
  have c29795 := (publicBatchWrapper86_copies931 a h).2.2.2.1
  have e_465_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_9
  simp only [← c29793, ← c29794, ← c29795] at e_465_9
  have hr := e_465_9
  linear_combination hr

theorem publicBatchWrapper86_f5557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 43) = a (.wire 18 51) * a (.virt 3283) := by
  have c29796 := (publicBatchWrapper86_copies931 a h).2.2.2.2.1
  have c29797 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.1
  have c29798 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.1
  have e_465_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_10
  simp only [← c29796, ← c29797, ← c29798] at e_465_10
  have hr := e_465_10
  linear_combination hr

theorem publicBatchWrapper86_f5558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 47) = a (.wire 18 51) * a (.virt 3284) := by
  have c29799 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.1
  have c29800 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.1
  have c29801 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.1
  have e_465_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_11
  simp only [← c29799, ← c29800, ← c29801] at e_465_11
  have hr := e_465_11
  linear_combination hr

theorem publicBatchWrapper86_f5559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 51) = a (.wire 18 51) * a (.virt 3285) := by
  have c29802 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29803 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29804 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_12
  simp only [← c29802, ← c29803, ← c29804] at e_465_12
  have hr := e_465_12
  linear_combination hr

theorem publicBatchWrapper86_f5560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 55) = a (.wire 18 51) * a (.virt 3286) := by
  have c29805 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29806 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29807 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_13
  simp only [← c29805, ← c29806, ← c29807] at e_465_13
  have hr := e_465_13
  linear_combination hr

theorem publicBatchWrapper86_f5561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 59) = a (.wire 18 51) * a (.virt 3287) := by
  have c29808 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29809 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29810 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_14
  simp only [← c29808, ← c29809, ← c29810] at e_465_14
  have hr := e_465_14
  linear_combination hr

theorem publicBatchWrapper86_f5562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 63) = a (.wire 18 51) * a (.virt 3288) := by
  have c29811 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29812 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29813 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_15
  simp only [← c29811, ← c29812, ← c29813] at e_465_15
  have hr := e_465_15
  linear_combination hr

theorem publicBatchWrapper86_f5563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 67) = a (.wire 18 51) * a (.virt 3289) := by
  have c29814 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29815 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29816 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_16
  simp only [← c29814, ← c29815, ← c29816] at e_465_16
  have hr := e_465_16
  linear_combination hr

theorem publicBatchWrapper86_f5564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 71) = a (.wire 18 51) * a (.virt 3290) := by
  have c29817 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29818 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29819 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_17
  simp only [← c29817, ← c29818, ← c29819] at e_465_17
  have hr := e_465_17
  linear_combination hr

theorem publicBatchWrapper86_f5565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 75) = a (.wire 18 51) * a (.virt 3291) := by
  have c29820 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29821 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29822 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_465_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_18
  simp only [← c29820, ← c29821, ← c29822] at e_465_18
  have hr := e_465_18
  linear_combination hr

theorem publicBatchWrapper86_f5566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 465 79) = a (.wire 18 51) * a (.virt 3292) := by
  have c29823 := (publicBatchWrapper86_copies931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29824 := (publicBatchWrapper86_copies932 a h).1
  have c29825 := (publicBatchWrapper86_copies932 a h).2.1
  have e_465_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row465 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_465_19
  simp only [← c29823, ← c29824, ← c29825] at e_465_19
  have hr := e_465_19
  linear_combination hr

theorem publicBatchWrapper86_f5567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 3) = a (.wire 18 51) * a (.virt 3293) := by
  have c29826 := (publicBatchWrapper86_copies932 a h).2.2.1
  have c29827 := (publicBatchWrapper86_copies932 a h).2.2.2.1
  have c29828 := (publicBatchWrapper86_copies932 a h).2.2.2.2.1
  have e_466_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_0
  simp only [← c29826, ← c29827, ← c29828] at e_466_0
  have hr := e_466_0
  linear_combination hr

theorem publicBatchWrapper86_f5568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 7) = a (.wire 18 51) * a (.virt 3294) := by
  have c29829 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.1
  have c29830 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.1
  have c29831 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.1
  have e_466_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_1
  simp only [← c29829, ← c29830, ← c29831] at e_466_1
  have hr := e_466_1
  linear_combination hr

theorem publicBatchWrapper86_f5569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 11) = a (.wire 18 51) * a (.virt 3295) := by
  have c29832 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.1
  have c29833 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.1
  have c29834 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_466_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_2
  simp only [← c29832, ← c29833, ← c29834] at e_466_2
  have hr := e_466_2
  linear_combination hr

theorem publicBatchWrapper86_f5570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 15) = a (.wire 18 51) * a (.virt 3296) := by
  have c29835 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29836 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29837 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_3
  simp only [← c29835, ← c29836, ← c29837] at e_466_3
  have hr := e_466_3
  linear_combination hr

theorem publicBatchWrapper86_f5571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 19) = a (.wire 18 51) * a (.virt 3297) := by
  have c29838 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29839 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29840 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_4
  simp only [← c29838, ← c29839, ← c29840] at e_466_4
  have hr := e_466_4
  linear_combination hr

theorem publicBatchWrapper86_f5572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 23) = a (.wire 18 51) * a (.virt 3298) := by
  have c29841 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29842 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29843 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_5
  simp only [← c29841, ← c29842, ← c29843] at e_466_5
  have hr := e_466_5
  linear_combination hr

theorem publicBatchWrapper86_f5573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 27) = a (.wire 18 51) * a (.virt 3299) := by
  have c29844 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29845 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29846 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_6
  simp only [← c29844, ← c29845, ← c29846] at e_466_6
  have hr := e_466_6
  linear_combination hr

theorem publicBatchWrapper86_f5574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 31) = a (.wire 18 51) * a (.virt 3300) := by
  have c29847 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29848 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29849 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_7
  simp only [← c29847, ← c29848, ← c29849] at e_466_7
  have hr := e_466_7
  linear_combination hr

theorem publicBatchWrapper86_f5575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 35) = a (.wire 18 51) * a (.virt 3301) := by
  have c29850 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29851 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29852 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_8
  simp only [← c29850, ← c29851, ← c29852] at e_466_8
  have hr := e_466_8
  linear_combination hr

theorem publicBatchWrapper86_f5576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 39) = a (.wire 18 51) * a (.virt 3302) := by
  have c29853 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29854 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29855 := (publicBatchWrapper86_copies932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_466_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_9
  simp only [← c29853, ← c29854, ← c29855] at e_466_9
  have hr := e_466_9
  linear_combination hr

theorem publicBatchWrapper86_f5577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 43) = a (.wire 18 51) * a (.virt 3303) := by
  have c29856 := (publicBatchWrapper86_copies933 a h).1
  have c29857 := (publicBatchWrapper86_copies933 a h).2.1
  have c29858 := (publicBatchWrapper86_copies933 a h).2.2.1
  have e_466_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_10
  simp only [← c29856, ← c29857, ← c29858] at e_466_10
  have hr := e_466_10
  linear_combination hr

theorem publicBatchWrapper86_f5578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 47) = a (.wire 18 51) * a (.virt 3304) := by
  have c29859 := (publicBatchWrapper86_copies933 a h).2.2.2.1
  have c29860 := (publicBatchWrapper86_copies933 a h).2.2.2.2.1
  have c29861 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.1
  have e_466_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_11
  simp only [← c29859, ← c29860, ← c29861] at e_466_11
  have hr := e_466_11
  linear_combination hr

theorem publicBatchWrapper86_f5579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 51) = a (.wire 18 51) * a (.virt 3305) := by
  have c29862 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.1
  have c29863 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.1
  have c29864 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.1
  have e_466_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_12
  simp only [← c29862, ← c29863, ← c29864] at e_466_12
  have hr := e_466_12
  linear_combination hr

theorem publicBatchWrapper86_f5580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 55) = a (.wire 18 51) * a (.virt 3306) := by
  have c29865 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.1
  have c29866 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29867 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_13
  simp only [← c29865, ← c29866, ← c29867] at e_466_13
  have hr := e_466_13
  linear_combination hr

theorem publicBatchWrapper86_f5581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 59) = a (.wire 18 51) * a (.virt 3307) := by
  have c29868 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29869 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29870 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_14
  simp only [← c29868, ← c29869, ← c29870] at e_466_14
  have hr := e_466_14
  linear_combination hr

theorem publicBatchWrapper86_f5582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 63) = a (.wire 18 51) * a (.virt 3308) := by
  have c29871 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29872 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29873 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_15
  simp only [← c29871, ← c29872, ← c29873] at e_466_15
  have hr := e_466_15
  linear_combination hr

theorem publicBatchWrapper86_f5583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 67) = a (.wire 18 51) * a (.virt 3309) := by
  have c29874 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29875 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29876 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_16
  simp only [← c29874, ← c29875, ← c29876] at e_466_16
  have hr := e_466_16
  linear_combination hr

theorem publicBatchWrapper86_f5584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 71) = a (.wire 18 51) * a (.virt 3310) := by
  have c29877 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29878 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29879 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_17
  simp only [← c29877, ← c29878, ← c29879] at e_466_17
  have hr := e_466_17
  linear_combination hr

theorem publicBatchWrapper86_f5585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 75) = a (.wire 18 51) * a (.virt 3311) := by
  have c29880 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29881 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29882 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_18
  simp only [← c29880, ← c29881, ← c29882] at e_466_18
  have hr := e_466_18
  linear_combination hr

theorem publicBatchWrapper86_f5586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 466 79) = a (.wire 18 51) * a (.virt 3312) := by
  have c29883 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29884 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29885 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_466_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row466 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_466_19
  simp only [← c29883, ← c29884, ← c29885] at e_466_19
  have hr := e_466_19
  linear_combination hr

theorem publicBatchWrapper86_f5587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 3) = a (.wire 18 51) * a (.virt 3313) := by
  have c29886 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29887 := (publicBatchWrapper86_copies933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29888 := (publicBatchWrapper86_copies934 a h).1
  have e_467_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_0
  simp only [← c29886, ← c29887, ← c29888] at e_467_0
  have hr := e_467_0
  linear_combination hr

theorem publicBatchWrapper86_f5588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 7) = a (.wire 18 51) * a (.virt 3314) := by
  have c29889 := (publicBatchWrapper86_copies934 a h).2.1
  have c29890 := (publicBatchWrapper86_copies934 a h).2.2.1
  have c29891 := (publicBatchWrapper86_copies934 a h).2.2.2.1
  have e_467_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_1
  simp only [← c29889, ← c29890, ← c29891] at e_467_1
  have hr := e_467_1
  linear_combination hr

theorem publicBatchWrapper86_f5589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 11) = a (.wire 18 51) * a (.virt 3315) := by
  have c29892 := (publicBatchWrapper86_copies934 a h).2.2.2.2.1
  have c29893 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.1
  have c29894 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.1
  have e_467_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_2
  simp only [← c29892, ← c29893, ← c29894] at e_467_2
  have hr := e_467_2
  linear_combination hr

theorem publicBatchWrapper86_f5590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 15) = a (.wire 18 51) * a (.virt 3316) := by
  have c29895 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.1
  have c29896 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.1
  have c29897 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.1
  have e_467_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_3
  simp only [← c29895, ← c29896, ← c29897] at e_467_3
  have hr := e_467_3
  linear_combination hr

theorem publicBatchWrapper86_f5591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 19) = a (.wire 18 51) * a (.virt 3317) := by
  have c29898 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29899 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29900 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_4
  simp only [← c29898, ← c29899, ← c29900] at e_467_4
  have hr := e_467_4
  linear_combination hr

theorem publicBatchWrapper86_f5592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 23) = a (.wire 18 51) * a (.virt 3318) := by
  have c29901 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29902 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29903 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_5
  simp only [← c29901, ← c29902, ← c29903] at e_467_5
  have hr := e_467_5
  linear_combination hr

theorem publicBatchWrapper86_f5593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 27) = a (.wire 18 51) * a (.virt 3319) := by
  have c29904 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29905 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29906 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_6
  simp only [← c29904, ← c29905, ← c29906] at e_467_6
  have hr := e_467_6
  linear_combination hr

theorem publicBatchWrapper86_f5594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 31) = a (.wire 18 51) * a (.virt 3320) := by
  have c29907 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29908 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29909 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_7
  simp only [← c29907, ← c29908, ← c29909] at e_467_7
  have hr := e_467_7
  linear_combination hr

theorem publicBatchWrapper86_f5595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 35) = a (.wire 18 51) * a (.virt 3321) := by
  have c29910 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29911 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29912 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_8
  simp only [← c29910, ← c29911, ← c29912] at e_467_8
  have hr := e_467_8
  linear_combination hr

theorem publicBatchWrapper86_f5596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 39) = a (.wire 18 51) * a (.virt 3322) := by
  have c29913 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29914 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29915 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_9
  simp only [← c29913, ← c29914, ← c29915] at e_467_9
  have hr := e_467_9
  linear_combination hr

theorem publicBatchWrapper86_f5597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 43) = a (.wire 18 51) * a (.virt 3323) := by
  have c29916 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29917 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29918 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_10
  simp only [← c29916, ← c29917, ← c29918] at e_467_10
  have hr := e_467_10
  linear_combination hr

theorem publicBatchWrapper86_f5598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 47) = a (.wire 18 51) * a (.virt 3324) := by
  have c29919 := (publicBatchWrapper86_copies934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29920 := (publicBatchWrapper86_copies935 a h).1
  have c29921 := (publicBatchWrapper86_copies935 a h).2.1
  have e_467_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_11
  simp only [← c29919, ← c29920, ← c29921] at e_467_11
  have hr := e_467_11
  linear_combination hr

theorem publicBatchWrapper86_f5599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 51) = a (.wire 18 51) * a (.virt 3325) := by
  have c29922 := (publicBatchWrapper86_copies935 a h).2.2.1
  have c29923 := (publicBatchWrapper86_copies935 a h).2.2.2.1
  have c29924 := (publicBatchWrapper86_copies935 a h).2.2.2.2.1
  have e_467_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_12
  simp only [← c29922, ← c29923, ← c29924] at e_467_12
  have hr := e_467_12
  linear_combination hr

theorem publicBatchWrapper86_f5600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 55) = a (.wire 18 51) * a (.virt 3326) := by
  have c29925 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.1
  have c29926 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.1
  have c29927 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.1
  have e_467_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_13
  simp only [← c29925, ← c29926, ← c29927] at e_467_13
  have hr := e_467_13
  linear_combination hr

theorem publicBatchWrapper86_f5601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 59) = a (.wire 18 51) * a (.virt 3327) := by
  have c29928 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.1
  have c29929 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.1
  have c29930 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_467_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_14
  simp only [← c29928, ← c29929, ← c29930] at e_467_14
  have hr := e_467_14
  linear_combination hr

theorem publicBatchWrapper86_f5602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 63) = a (.wire 18 51) * a (.virt 3328) := by
  have c29931 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29932 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29933 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_15
  simp only [← c29931, ← c29932, ← c29933] at e_467_15
  have hr := e_467_15
  linear_combination hr

theorem publicBatchWrapper86_f5603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 67) = a (.wire 18 51) * a (.virt 3329) := by
  have c29934 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29935 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29936 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_16
  simp only [← c29934, ← c29935, ← c29936] at e_467_16
  have hr := e_467_16
  linear_combination hr

theorem publicBatchWrapper86_f5604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 71) = a (.wire 18 51) * a (.virt 3330) := by
  have c29937 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29938 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29939 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_17
  simp only [← c29937, ← c29938, ← c29939] at e_467_17
  have hr := e_467_17
  linear_combination hr

theorem publicBatchWrapper86_f5605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 75) = a (.wire 18 51) * a (.virt 3331) := by
  have c29940 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29941 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29942 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_18
  simp only [← c29940, ← c29941, ← c29942] at e_467_18
  have hr := e_467_18
  linear_combination hr

theorem publicBatchWrapper86_f5606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 467 79) = a (.wire 18 51) * a (.virt 3332) := by
  have c29943 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29944 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29945 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_467_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row467 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_467_19
  simp only [← c29943, ← c29944, ← c29945] at e_467_19
  have hr := e_467_19
  linear_combination hr

theorem publicBatchWrapper86_f5607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 3) = a (.wire 18 51) * a (.virt 3333) := by
  have c29946 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29947 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29948 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_0
  simp only [← c29946, ← c29947, ← c29948] at e_468_0
  have hr := e_468_0
  linear_combination hr

theorem publicBatchWrapper86_f5608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 7) = a (.wire 18 51) * a (.virt 3334) := by
  have c29949 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29950 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29951 := (publicBatchWrapper86_copies935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_468_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_1
  simp only [← c29949, ← c29950, ← c29951] at e_468_1
  have hr := e_468_1
  linear_combination hr

theorem publicBatchWrapper86_f5609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 11) = a (.wire 18 51) * a (.virt 3335) := by
  have c29952 := (publicBatchWrapper86_copies936 a h).1
  have c29953 := (publicBatchWrapper86_copies936 a h).2.1
  have c29954 := (publicBatchWrapper86_copies936 a h).2.2.1
  have e_468_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_2
  simp only [← c29952, ← c29953, ← c29954] at e_468_2
  have hr := e_468_2
  linear_combination hr

theorem publicBatchWrapper86_f5610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 15) = a (.wire 18 51) * a (.virt 3336) := by
  have c29955 := (publicBatchWrapper86_copies936 a h).2.2.2.1
  have c29956 := (publicBatchWrapper86_copies936 a h).2.2.2.2.1
  have c29957 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.1
  have e_468_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_3
  simp only [← c29955, ← c29956, ← c29957] at e_468_3
  have hr := e_468_3
  linear_combination hr

theorem publicBatchWrapper86_f5611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 19) = a (.wire 18 51) * a (.virt 3337) := by
  have c29958 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.1
  have c29959 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.1
  have c29960 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.1
  have e_468_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_4
  simp only [← c29958, ← c29959, ← c29960] at e_468_4
  have hr := e_468_4
  linear_combination hr

theorem publicBatchWrapper86_f5612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 23) = a (.wire 18 51) * a (.virt 3338) := by
  have c29961 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.1
  have c29962 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29963 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_5
  simp only [← c29961, ← c29962, ← c29963] at e_468_5
  have hr := e_468_5
  linear_combination hr

theorem publicBatchWrapper86_f5613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 27) = a (.wire 18 51) * a (.virt 3339) := by
  have c29964 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29965 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29966 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_6
  simp only [← c29964, ← c29965, ← c29966] at e_468_6
  have hr := e_468_6
  linear_combination hr

theorem publicBatchWrapper86_f5614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 31) = a (.wire 18 51) * a (.virt 3340) := by
  have c29967 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29968 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29969 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_7
  simp only [← c29967, ← c29968, ← c29969] at e_468_7
  have hr := e_468_7
  linear_combination hr

theorem publicBatchWrapper86_f5615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 35) = a (.wire 18 51) * a (.virt 3341) := by
  have c29970 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29971 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29972 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_8
  simp only [← c29970, ← c29971, ← c29972] at e_468_8
  have hr := e_468_8
  linear_combination hr

theorem publicBatchWrapper86_f5616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 39) = a (.wire 18 51) * a (.virt 3342) := by
  have c29973 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29974 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29975 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_9
  simp only [← c29973, ← c29974, ← c29975] at e_468_9
  have hr := e_468_9
  linear_combination hr

theorem publicBatchWrapper86_f5617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 43) = a (.wire 18 51) * a (.virt 3343) := by
  have c29976 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29977 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29978 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_10
  simp only [← c29976, ← c29977, ← c29978] at e_468_10
  have hr := e_468_10
  linear_combination hr

theorem publicBatchWrapper86_f5618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 47) = a (.wire 18 51) * a (.virt 3344) := by
  have c29979 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29980 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29981 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_11
  simp only [← c29979, ← c29980, ← c29981] at e_468_11
  have hr := e_468_11
  linear_combination hr

theorem publicBatchWrapper86_f5619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 51) = a (.wire 18 51) * a (.virt 3345) := by
  have c29982 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29983 := (publicBatchWrapper86_copies936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c29984 := (publicBatchWrapper86_copies937 a h).1
  have e_468_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_12
  simp only [← c29982, ← c29983, ← c29984] at e_468_12
  have hr := e_468_12
  linear_combination hr

theorem publicBatchWrapper86_f5620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 55) = a (.wire 18 51) * a (.virt 3346) := by
  have c29985 := (publicBatchWrapper86_copies937 a h).2.1
  have c29986 := (publicBatchWrapper86_copies937 a h).2.2.1
  have c29987 := (publicBatchWrapper86_copies937 a h).2.2.2.1
  have e_468_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_13
  simp only [← c29985, ← c29986, ← c29987] at e_468_13
  have hr := e_468_13
  linear_combination hr

theorem publicBatchWrapper86_f5621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 59) = a (.wire 18 51) * a (.virt 3347) := by
  have c29988 := (publicBatchWrapper86_copies937 a h).2.2.2.2.1
  have c29989 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.1
  have c29990 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.1
  have e_468_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_14
  simp only [← c29988, ← c29989, ← c29990] at e_468_14
  have hr := e_468_14
  linear_combination hr

theorem publicBatchWrapper86_f5622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 63) = a (.wire 18 51) * a (.virt 3348) := by
  have c29991 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.1
  have c29992 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.1
  have c29993 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.1
  have e_468_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_15
  simp only [← c29991, ← c29992, ← c29993] at e_468_15
  have hr := e_468_15
  linear_combination hr

theorem publicBatchWrapper86_f5623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 67) = a (.wire 18 51) * a (.virt 3349) := by
  have c29994 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.1
  have c29995 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c29996 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_16
  simp only [← c29994, ← c29995, ← c29996] at e_468_16
  have hr := e_468_16
  linear_combination hr

theorem publicBatchWrapper86_f5624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 71) = a (.wire 18 51) * a (.virt 3350) := by
  have c29997 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29998 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29999 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_17
  simp only [← c29997, ← c29998, ← c29999] at e_468_17
  have hr := e_468_17
  linear_combination hr

theorem publicBatchWrapper86_f5625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 75) = a (.wire 18 51) * a (.virt 3351) := by
  have c30000 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30001 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30002 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_18
  simp only [← c30000, ← c30001, ← c30002] at e_468_18
  have hr := e_468_18
  linear_combination hr

theorem publicBatchWrapper86_f5626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 468 79) = a (.wire 18 51) * a (.virt 3352) := by
  have c30003 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30004 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30005 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_468_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row468 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_468_19
  simp only [← c30003, ← c30004, ← c30005] at e_468_19
  have hr := e_468_19
  linear_combination hr

theorem publicBatchWrapper86_f5627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 3) = a (.wire 18 51) * a (.virt 3353) := by
  have c30006 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30007 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30008 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_0
  simp only [← c30006, ← c30007, ← c30008] at e_469_0
  have hr := e_469_0
  linear_combination hr

theorem publicBatchWrapper86_f5628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 7) = a (.wire 18 51) * a (.virt 3354) := by
  have c30009 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30010 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30011 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_1
  simp only [← c30009, ← c30010, ← c30011] at e_469_1
  have hr := e_469_1
  linear_combination hr

theorem publicBatchWrapper86_f5629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 11) = a (.wire 18 51) * a (.virt 3355) := by
  have c30012 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30013 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30014 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_2
  simp only [← c30012, ← c30013, ← c30014] at e_469_2
  have hr := e_469_2
  linear_combination hr

theorem publicBatchWrapper86_f5630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 15) = a (.wire 18 51) * a (.virt 3356) := by
  have c30015 := (publicBatchWrapper86_copies937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30016 := (publicBatchWrapper86_copies938 a h).1
  have c30017 := (publicBatchWrapper86_copies938 a h).2.1
  have e_469_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_3
  simp only [← c30015, ← c30016, ← c30017] at e_469_3
  have hr := e_469_3
  linear_combination hr

theorem publicBatchWrapper86_f5631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 19) = a (.wire 18 51) * a (.virt 3357) := by
  have c30018 := (publicBatchWrapper86_copies938 a h).2.2.1
  have c30019 := (publicBatchWrapper86_copies938 a h).2.2.2.1
  have c30020 := (publicBatchWrapper86_copies938 a h).2.2.2.2.1
  have e_469_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_4
  simp only [← c30018, ← c30019, ← c30020] at e_469_4
  have hr := e_469_4
  linear_combination hr

theorem publicBatchWrapper86_f5632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 23) = a (.wire 18 51) * a (.virt 3358) := by
  have c30021 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.1
  have c30022 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.1
  have c30023 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.1
  have e_469_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_5
  simp only [← c30021, ← c30022, ← c30023] at e_469_5
  have hr := e_469_5
  linear_combination hr

theorem publicBatchWrapper86_f5633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 27) = a (.wire 18 51) * a (.virt 3359) := by
  have c30024 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.1
  have c30025 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.1
  have c30026 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_469_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_6
  simp only [← c30024, ← c30025, ← c30026] at e_469_6
  have hr := e_469_6
  linear_combination hr

theorem publicBatchWrapper86_f5634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 31) = a (.wire 18 51) * a (.virt 3360) := by
  have c30027 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30028 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30029 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_7
  simp only [← c30027, ← c30028, ← c30029] at e_469_7
  have hr := e_469_7
  linear_combination hr

theorem publicBatchWrapper86_f5635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 35) = a (.wire 18 51) * a (.virt 3361) := by
  have c30030 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30031 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30032 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_8
  simp only [← c30030, ← c30031, ← c30032] at e_469_8
  have hr := e_469_8
  linear_combination hr

theorem publicBatchWrapper86_f5636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 39) = a (.wire 18 51) * a (.virt 3362) := by
  have c30033 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30034 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30035 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_9
  simp only [← c30033, ← c30034, ← c30035] at e_469_9
  have hr := e_469_9
  linear_combination hr

theorem publicBatchWrapper86_f5637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 43) = a (.wire 18 51) * a (.virt 3363) := by
  have c30036 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30037 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30038 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_10
  simp only [← c30036, ← c30037, ← c30038] at e_469_10
  have hr := e_469_10
  linear_combination hr

theorem publicBatchWrapper86_f5638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 47) = a (.wire 18 51) * a (.virt 3364) := by
  have c30039 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30040 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30041 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_11
  simp only [← c30039, ← c30040, ← c30041] at e_469_11
  have hr := e_469_11
  linear_combination hr

theorem publicBatchWrapper86_f5639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 51) = a (.wire 18 51) * a (.virt 3365) := by
  have c30042 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30043 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30044 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_12
  simp only [← c30042, ← c30043, ← c30044] at e_469_12
  have hr := e_469_12
  linear_combination hr

theorem publicBatchWrapper86_f5640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 55) = a (.wire 18 51) * a (.virt 3366) := by
  have c30045 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30046 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30047 := (publicBatchWrapper86_copies938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_469_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_13
  simp only [← c30045, ← c30046, ← c30047] at e_469_13
  have hr := e_469_13
  linear_combination hr

theorem publicBatchWrapper86_f5641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 59) = a (.wire 18 51) * a (.virt 3367) := by
  have c30048 := (publicBatchWrapper86_copies939 a h).1
  have c30049 := (publicBatchWrapper86_copies939 a h).2.1
  have c30050 := (publicBatchWrapper86_copies939 a h).2.2.1
  have e_469_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_14
  simp only [← c30048, ← c30049, ← c30050] at e_469_14
  have hr := e_469_14
  linear_combination hr

theorem publicBatchWrapper86_f5642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 63) = a (.wire 18 51) * a (.virt 3368) := by
  have c30051 := (publicBatchWrapper86_copies939 a h).2.2.2.1
  have c30052 := (publicBatchWrapper86_copies939 a h).2.2.2.2.1
  have c30053 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.1
  have e_469_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_15
  simp only [← c30051, ← c30052, ← c30053] at e_469_15
  have hr := e_469_15
  linear_combination hr

theorem publicBatchWrapper86_f5643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 67) = a (.wire 18 51) * a (.virt 3369) := by
  have c30054 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.1
  have c30055 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.1
  have c30056 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.1
  have e_469_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_16
  simp only [← c30054, ← c30055, ← c30056] at e_469_16
  have hr := e_469_16
  linear_combination hr

theorem publicBatchWrapper86_f5644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 71) = a (.wire 20 7) * a (.virt 3410) := by
  have c30057 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.1
  have c30058 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30059 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_17
  simp only [← c30057, ← c30058, ← c30059] at e_469_17
  have hr := e_469_17
  linear_combination hr

theorem publicBatchWrapper86_f5645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 75) = a (.wire 20 7) * a (.virt 3411) := by
  have c30060 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30061 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30062 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_18
  simp only [← c30060, ← c30061, ← c30062] at e_469_18
  have hr := e_469_18
  linear_combination hr

theorem publicBatchWrapper86_f5646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 469 79) = a (.wire 20 7) * a (.virt 3412) := by
  have c30063 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30064 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30065 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_469_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row469 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_469_19
  simp only [← c30063, ← c30064, ← c30065] at e_469_19
  have hr := e_469_19
  linear_combination hr

theorem publicBatchWrapper86_f5647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 3) = a (.wire 20 7) * a (.virt 3413) := by
  have c30066 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30067 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30068 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_0
  simp only [← c30066, ← c30067, ← c30068] at e_470_0
  have hr := e_470_0
  linear_combination hr

theorem publicBatchWrapper86_f5648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 7) = a (.wire 20 7) * a (.virt 3414) := by
  have c30069 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30070 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30071 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_1
  simp only [← c30069, ← c30070, ← c30071] at e_470_1
  have hr := e_470_1
  linear_combination hr

theorem publicBatchWrapper86_f5649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 11) = a (.wire 20 7) * a (.virt 3415) := by
  have c30072 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30073 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30074 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_2
  simp only [← c30072, ← c30073, ← c30074] at e_470_2
  have hr := e_470_2
  linear_combination hr

theorem publicBatchWrapper86_f5650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 15) = a (.wire 20 7) * a (.virt 3416) := by
  have c30075 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30076 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30077 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_3
  simp only [← c30075, ← c30076, ← c30077] at e_470_3
  have hr := e_470_3
  linear_combination hr

theorem publicBatchWrapper86_f5651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 19) = a (.wire 20 7) * a (.virt 3417) := by
  have c30078 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30079 := (publicBatchWrapper86_copies939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30080 := (publicBatchWrapper86_copies940 a h).1
  have e_470_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_4
  simp only [← c30078, ← c30079, ← c30080] at e_470_4
  have hr := e_470_4
  linear_combination hr

theorem publicBatchWrapper86_f5652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 23) = a (.wire 20 7) * a (.virt 3418) := by
  have c30081 := (publicBatchWrapper86_copies940 a h).2.1
  have c30082 := (publicBatchWrapper86_copies940 a h).2.2.1
  have c30083 := (publicBatchWrapper86_copies940 a h).2.2.2.1
  have e_470_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_5
  simp only [← c30081, ← c30082, ← c30083] at e_470_5
  have hr := e_470_5
  linear_combination hr

theorem publicBatchWrapper86_f5653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 27) = a (.wire 20 7) * a (.virt 3419) := by
  have c30084 := (publicBatchWrapper86_copies940 a h).2.2.2.2.1
  have c30085 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.1
  have c30086 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.1
  have e_470_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_6
  simp only [← c30084, ← c30085, ← c30086] at e_470_6
  have hr := e_470_6
  linear_combination hr

theorem publicBatchWrapper86_f5654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 31) = a (.wire 20 7) * a (.virt 3420) := by
  have c30087 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.1
  have c30088 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.1
  have c30089 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.1
  have e_470_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_7
  simp only [← c30087, ← c30088, ← c30089] at e_470_7
  have hr := e_470_7
  linear_combination hr

theorem publicBatchWrapper86_f5655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 35) = a (.wire 20 7) * a (.virt 3421) := by
  have c30090 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30091 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30092 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_8
  simp only [← c30090, ← c30091, ← c30092] at e_470_8
  have hr := e_470_8
  linear_combination hr

theorem publicBatchWrapper86_f5656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 39) = a (.wire 20 7) * a (.virt 3422) := by
  have c30093 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30094 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30095 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_9
  simp only [← c30093, ← c30094, ← c30095] at e_470_9
  have hr := e_470_9
  linear_combination hr

theorem publicBatchWrapper86_f5657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 43) = a (.wire 20 7) * a (.virt 3423) := by
  have c30096 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30097 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30098 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_10
  simp only [← c30096, ← c30097, ← c30098] at e_470_10
  have hr := e_470_10
  linear_combination hr

theorem publicBatchWrapper86_f5658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 47) = a (.wire 20 7) * a (.virt 3424) := by
  have c30099 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30100 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30101 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_11
  simp only [← c30099, ← c30100, ← c30101] at e_470_11
  have hr := e_470_11
  linear_combination hr

theorem publicBatchWrapper86_f5659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 51) = a (.wire 20 7) * a (.virt 3425) := by
  have c30102 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30103 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30104 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_12
  simp only [← c30102, ← c30103, ← c30104] at e_470_12
  have hr := e_470_12
  linear_combination hr

theorem publicBatchWrapper86_f5660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 55) = a (.wire 20 7) * a (.virt 3426) := by
  have c30105 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30106 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30107 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_13
  simp only [← c30105, ← c30106, ← c30107] at e_470_13
  have hr := e_470_13
  linear_combination hr

theorem publicBatchWrapper86_f5661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 59) = a (.wire 20 7) * a (.virt 3427) := by
  have c30108 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30109 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30110 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_14
  simp only [← c30108, ← c30109, ← c30110] at e_470_14
  have hr := e_470_14
  linear_combination hr

theorem publicBatchWrapper86_f5662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 63) = a (.wire 20 7) * a (.virt 3428) := by
  have c30111 := (publicBatchWrapper86_copies940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30112 := (publicBatchWrapper86_copies941 a h).1
  have c30113 := (publicBatchWrapper86_copies941 a h).2.1
  have e_470_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_15
  simp only [← c30111, ← c30112, ← c30113] at e_470_15
  have hr := e_470_15
  linear_combination hr

theorem publicBatchWrapper86_f5663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 67) = a (.wire 20 7) * a (.virt 3429) := by
  have c30114 := (publicBatchWrapper86_copies941 a h).2.2.1
  have c30115 := (publicBatchWrapper86_copies941 a h).2.2.2.1
  have c30116 := (publicBatchWrapper86_copies941 a h).2.2.2.2.1
  have e_470_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_16
  simp only [← c30114, ← c30115, ← c30116] at e_470_16
  have hr := e_470_16
  linear_combination hr

theorem publicBatchWrapper86_f5664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 71) = a (.wire 20 7) * a (.virt 3430) := by
  have c30117 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.1
  have c30118 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.1
  have c30119 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.1
  have e_470_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_17
  simp only [← c30117, ← c30118, ← c30119] at e_470_17
  have hr := e_470_17
  linear_combination hr

theorem publicBatchWrapper86_f5665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 75) = a (.wire 20 7) * a (.virt 3431) := by
  have c30120 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.1
  have c30121 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.1
  have c30122 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_470_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_18
  simp only [← c30120, ← c30121, ← c30122] at e_470_18
  have hr := e_470_18
  linear_combination hr

theorem publicBatchWrapper86_f5666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 470 79) = a (.wire 20 7) * a (.virt 3432) := by
  have c30123 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30124 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30125 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_470_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row470 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_470_19
  simp only [← c30123, ← c30124, ← c30125] at e_470_19
  have hr := e_470_19
  linear_combination hr

theorem publicBatchWrapper86_f5667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 3) = a (.wire 20 7) * a (.virt 3433) := by
  have c30126 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30127 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30128 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_0
  simp only [← c30126, ← c30127, ← c30128] at e_471_0
  have hr := e_471_0
  linear_combination hr

theorem publicBatchWrapper86_f5668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 7) = a (.wire 20 7) * a (.virt 3434) := by
  have c30129 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30130 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30131 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_1
  simp only [← c30129, ← c30130, ← c30131] at e_471_1
  have hr := e_471_1
  linear_combination hr

theorem publicBatchWrapper86_f5669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 11) = a (.wire 20 7) * a (.virt 3435) := by
  have c30132 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30133 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30134 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_2
  simp only [← c30132, ← c30133, ← c30134] at e_471_2
  have hr := e_471_2
  linear_combination hr

theorem publicBatchWrapper86_f5670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 15) = a (.wire 20 7) * a (.virt 3436) := by
  have c30135 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30136 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30137 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_3
  simp only [← c30135, ← c30136, ← c30137] at e_471_3
  have hr := e_471_3
  linear_combination hr

theorem publicBatchWrapper86_f5671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 19) = a (.wire 20 7) * a (.virt 3437) := by
  have c30138 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30139 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30140 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_4
  simp only [← c30138, ← c30139, ← c30140] at e_471_4
  have hr := e_471_4
  linear_combination hr

theorem publicBatchWrapper86_f5672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 23) = a (.wire 20 7) * a (.virt 3438) := by
  have c30141 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30142 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30143 := (publicBatchWrapper86_copies941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_471_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_5
  simp only [← c30141, ← c30142, ← c30143] at e_471_5
  have hr := e_471_5
  linear_combination hr

theorem publicBatchWrapper86_f5673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 27) = a (.wire 20 7) * a (.virt 3439) := by
  have c30144 := (publicBatchWrapper86_copies942 a h).1
  have c30145 := (publicBatchWrapper86_copies942 a h).2.1
  have c30146 := (publicBatchWrapper86_copies942 a h).2.2.1
  have e_471_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_6
  simp only [← c30144, ← c30145, ← c30146] at e_471_6
  have hr := e_471_6
  linear_combination hr

theorem publicBatchWrapper86_f5674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 31) = a (.wire 20 7) * a (.virt 3440) := by
  have c30147 := (publicBatchWrapper86_copies942 a h).2.2.2.1
  have c30148 := (publicBatchWrapper86_copies942 a h).2.2.2.2.1
  have c30149 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.1
  have e_471_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_7
  simp only [← c30147, ← c30148, ← c30149] at e_471_7
  have hr := e_471_7
  linear_combination hr

theorem publicBatchWrapper86_f5675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 35) = a (.wire 20 7) * a (.virt 3441) := by
  have c30150 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.1
  have c30151 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.1
  have c30152 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.1
  have e_471_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_8
  simp only [← c30150, ← c30151, ← c30152] at e_471_8
  have hr := e_471_8
  linear_combination hr

theorem publicBatchWrapper86_f5676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 39) = a (.wire 20 7) * a (.virt 3442) := by
  have c30153 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.1
  have c30154 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30155 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_9
  simp only [← c30153, ← c30154, ← c30155] at e_471_9
  have hr := e_471_9
  linear_combination hr

theorem publicBatchWrapper86_f5677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 43) = a (.wire 20 7) * a (.virt 3443) := by
  have c30156 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30157 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30158 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_10
  simp only [← c30156, ← c30157, ← c30158] at e_471_10
  have hr := e_471_10
  linear_combination hr

theorem publicBatchWrapper86_f5678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 47) = a (.wire 20 7) * a (.virt 3444) := by
  have c30159 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30160 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30161 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_11
  simp only [← c30159, ← c30160, ← c30161] at e_471_11
  have hr := e_471_11
  linear_combination hr

theorem publicBatchWrapper86_f5679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 51) = a (.wire 20 7) * a (.virt 3445) := by
  have c30162 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30163 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30164 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_12
  simp only [← c30162, ← c30163, ← c30164] at e_471_12
  have hr := e_471_12
  linear_combination hr

theorem publicBatchWrapper86_f5680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 55) = a (.wire 20 7) * a (.virt 3446) := by
  have c30165 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30166 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30167 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_13
  simp only [← c30165, ← c30166, ← c30167] at e_471_13
  have hr := e_471_13
  linear_combination hr

theorem publicBatchWrapper86_f5681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 59) = a (.wire 20 7) * a (.virt 3447) := by
  have c30168 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30169 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30170 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_14
  simp only [← c30168, ← c30169, ← c30170] at e_471_14
  have hr := e_471_14
  linear_combination hr

theorem publicBatchWrapper86_f5682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 63) = a (.wire 20 7) * a (.virt 3448) := by
  have c30171 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30172 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30173 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_471_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_15
  simp only [← c30171, ← c30172, ← c30173] at e_471_15
  have hr := e_471_15
  linear_combination hr

theorem publicBatchWrapper86_f5683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 67) = a (.wire 20 7) * a (.virt 3449) := by
  have c30174 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30175 := (publicBatchWrapper86_copies942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30176 := (publicBatchWrapper86_copies943 a h).1
  have e_471_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_16
  simp only [← c30174, ← c30175, ← c30176] at e_471_16
  have hr := e_471_16
  linear_combination hr

theorem publicBatchWrapper86_f5684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 71) = a (.wire 20 7) * a (.virt 3450) := by
  have c30177 := (publicBatchWrapper86_copies943 a h).2.1
  have c30178 := (publicBatchWrapper86_copies943 a h).2.2.1
  have c30179 := (publicBatchWrapper86_copies943 a h).2.2.2.1
  have e_471_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_17
  simp only [← c30177, ← c30178, ← c30179] at e_471_17
  have hr := e_471_17
  linear_combination hr

theorem publicBatchWrapper86_f5685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 75) = a (.wire 20 7) * a (.virt 3451) := by
  have c30180 := (publicBatchWrapper86_copies943 a h).2.2.2.2.1
  have c30181 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.1
  have c30182 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.1
  have e_471_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_18
  simp only [← c30180, ← c30181, ← c30182] at e_471_18
  have hr := e_471_18
  linear_combination hr

theorem publicBatchWrapper86_f5686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 471 79) = a (.wire 20 7) * a (.virt 3452) := by
  have c30183 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.1
  have c30184 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.1
  have c30185 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.1
  have e_471_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row471 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_471_19
  simp only [← c30183, ← c30184, ← c30185] at e_471_19
  have hr := e_471_19
  linear_combination hr

theorem publicBatchWrapper86_f5687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 3) = a (.wire 20 7) * a (.virt 3453) := by
  have c30186 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30187 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30188 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_0
  simp only [← c30186, ← c30187, ← c30188] at e_472_0
  have hr := e_472_0
  linear_combination hr

theorem publicBatchWrapper86_f5688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 7) = a (.wire 20 7) * a (.virt 3454) := by
  have c30189 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30190 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30191 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_1
  simp only [← c30189, ← c30190, ← c30191] at e_472_1
  have hr := e_472_1
  linear_combination hr

theorem publicBatchWrapper86_f5689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 11) = a (.wire 20 7) * a (.virt 3455) := by
  have c30192 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30193 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30194 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_2
  simp only [← c30192, ← c30193, ← c30194] at e_472_2
  have hr := e_472_2
  linear_combination hr

theorem publicBatchWrapper86_f5690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 15) = a (.wire 20 7) * a (.virt 3456) := by
  have c30195 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30196 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30197 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_3
  simp only [← c30195, ← c30196, ← c30197] at e_472_3
  have hr := e_472_3
  linear_combination hr

theorem publicBatchWrapper86_f5691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 19) = a (.wire 20 7) * a (.virt 3457) := by
  have c30198 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30199 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30200 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_4
  simp only [← c30198, ← c30199, ← c30200] at e_472_4
  have hr := e_472_4
  linear_combination hr

theorem publicBatchWrapper86_f5692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 23) = a (.wire 20 7) * a (.virt 3458) := by
  have c30201 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30202 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30203 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_5
  simp only [← c30201, ← c30202, ← c30203] at e_472_5
  have hr := e_472_5
  linear_combination hr

theorem publicBatchWrapper86_f5693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 27) = a (.wire 20 7) * a (.virt 3459) := by
  have c30204 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30205 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30206 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_6
  simp only [← c30204, ← c30205, ← c30206] at e_472_6
  have hr := e_472_6
  linear_combination hr

theorem publicBatchWrapper86_f5694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 31) = a (.wire 20 7) * a (.virt 3460) := by
  have c30207 := (publicBatchWrapper86_copies943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30208 := (publicBatchWrapper86_copies944 a h).1
  have c30209 := (publicBatchWrapper86_copies944 a h).2.1
  have e_472_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_7
  simp only [← c30207, ← c30208, ← c30209] at e_472_7
  have hr := e_472_7
  linear_combination hr

theorem publicBatchWrapper86_f5695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 35) = a (.wire 20 7) * a (.virt 3461) := by
  have c30210 := (publicBatchWrapper86_copies944 a h).2.2.1
  have c30211 := (publicBatchWrapper86_copies944 a h).2.2.2.1
  have c30212 := (publicBatchWrapper86_copies944 a h).2.2.2.2.1
  have e_472_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_8
  simp only [← c30210, ← c30211, ← c30212] at e_472_8
  have hr := e_472_8
  linear_combination hr

theorem publicBatchWrapper86_f5696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 39) = a (.wire 20 7) * a (.virt 3462) := by
  have c30213 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.1
  have c30214 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.1
  have c30215 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.1
  have e_472_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_9
  simp only [← c30213, ← c30214, ← c30215] at e_472_9
  have hr := e_472_9
  linear_combination hr

theorem publicBatchWrapper86_f5697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 43) = a (.wire 20 7) * a (.virt 3463) := by
  have c30216 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.1
  have c30217 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.1
  have c30218 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_472_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_10
  simp only [← c30216, ← c30217, ← c30218] at e_472_10
  have hr := e_472_10
  linear_combination hr

theorem publicBatchWrapper86_f5698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 47) = a (.wire 20 7) * a (.virt 3464) := by
  have c30219 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30220 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30221 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_11
  simp only [← c30219, ← c30220, ← c30221] at e_472_11
  have hr := e_472_11
  linear_combination hr

theorem publicBatchWrapper86_f5699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 51) = a (.wire 20 7) * a (.virt 3465) := by
  have c30222 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30223 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30224 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_12
  simp only [← c30222, ← c30223, ← c30224] at e_472_12
  have hr := e_472_12
  linear_combination hr

theorem publicBatchWrapper86_f5700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 55) = a (.wire 20 7) * a (.virt 3466) := by
  have c30225 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30226 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30227 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_13
  simp only [← c30225, ← c30226, ← c30227] at e_472_13
  have hr := e_472_13
  linear_combination hr

theorem publicBatchWrapper86_f5701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 59) = a (.wire 20 7) * a (.virt 3467) := by
  have c30228 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30229 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30230 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_14
  simp only [← c30228, ← c30229, ← c30230] at e_472_14
  have hr := e_472_14
  linear_combination hr

theorem publicBatchWrapper86_f5702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 63) = a (.wire 20 7) * a (.virt 3468) := by
  have c30231 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30232 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30233 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_15
  simp only [← c30231, ← c30232, ← c30233] at e_472_15
  have hr := e_472_15
  linear_combination hr

theorem publicBatchWrapper86_f5703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 67) = a (.wire 20 7) * a (.virt 3469) := by
  have c30234 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30235 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30236 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_472_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_16
  simp only [← c30234, ← c30235, ← c30236] at e_472_16
  have hr := e_472_16
  linear_combination hr

theorem publicBatchWrapper86_f5704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 71) = a (.wire 20 7) * a (.virt 3470) := by
  have c30237 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30238 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30239 := (publicBatchWrapper86_copies944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_472_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_17
  simp only [← c30237, ← c30238, ← c30239] at e_472_17
  have hr := e_472_17
  linear_combination hr

theorem publicBatchWrapper86_f5705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 75) = a (.wire 20 7) * a (.virt 3471) := by
  have c30240 := (publicBatchWrapper86_copies945 a h).1
  have c30241 := (publicBatchWrapper86_copies945 a h).2.1
  have c30242 := (publicBatchWrapper86_copies945 a h).2.2.1
  have e_472_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_18
  simp only [← c30240, ← c30241, ← c30242] at e_472_18
  have hr := e_472_18
  linear_combination hr

theorem publicBatchWrapper86_f5706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 472 79) = a (.wire 20 7) * a (.virt 3472) := by
  have c30243 := (publicBatchWrapper86_copies945 a h).2.2.2.1
  have c30244 := (publicBatchWrapper86_copies945 a h).2.2.2.2.1
  have c30245 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.1
  have e_472_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row472 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_472_19
  simp only [← c30243, ← c30244, ← c30245] at e_472_19
  have hr := e_472_19
  linear_combination hr

theorem publicBatchWrapper86_f5707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 3) = a (.wire 20 7) * a (.virt 3473) := by
  have c30246 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.1
  have c30247 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.1
  have c30248 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.1
  have e_473_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_0
  simp only [← c30246, ← c30247, ← c30248] at e_473_0
  have hr := e_473_0
  linear_combination hr

theorem publicBatchWrapper86_f5708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 7) = a (.wire 20 7) * a (.virt 3474) := by
  have c30249 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.1
  have c30250 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30251 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_1
  simp only [← c30249, ← c30250, ← c30251] at e_473_1
  have hr := e_473_1
  linear_combination hr

theorem publicBatchWrapper86_f5709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 11) = a (.wire 20 7) * a (.virt 3475) := by
  have c30252 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30253 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30254 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_2
  simp only [← c30252, ← c30253, ← c30254] at e_473_2
  have hr := e_473_2
  linear_combination hr

theorem publicBatchWrapper86_f5710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 15) = a (.wire 20 7) * a (.virt 3476) := by
  have c30255 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30256 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30257 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_3
  simp only [← c30255, ← c30256, ← c30257] at e_473_3
  have hr := e_473_3
  linear_combination hr

theorem publicBatchWrapper86_f5711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 19) = a (.wire 20 7) * a (.virt 3477) := by
  have c30258 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30259 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30260 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_4
  simp only [← c30258, ← c30259, ← c30260] at e_473_4
  have hr := e_473_4
  linear_combination hr

theorem publicBatchWrapper86_f5712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 23) = a (.wire 20 7) * a (.virt 3478) := by
  have c30261 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30262 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30263 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_5
  simp only [← c30261, ← c30262, ← c30263] at e_473_5
  have hr := e_473_5
  linear_combination hr

theorem publicBatchWrapper86_f5713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 27) = a (.wire 20 7) * a (.virt 3479) := by
  have c30264 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30265 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30266 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_6
  simp only [← c30264, ← c30265, ← c30266] at e_473_6
  have hr := e_473_6
  linear_combination hr

theorem publicBatchWrapper86_f5714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 31) = a (.wire 20 7) * a (.virt 3480) := by
  have c30267 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30268 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30269 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_7
  simp only [← c30267, ← c30268, ← c30269] at e_473_7
  have hr := e_473_7
  linear_combination hr

theorem publicBatchWrapper86_f5715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 35) = a (.wire 20 7) * a (.virt 3481) := by
  have c30270 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30271 := (publicBatchWrapper86_copies945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30272 := (publicBatchWrapper86_copies946 a h).1
  have e_473_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_8
  simp only [← c30270, ← c30271, ← c30272] at e_473_8
  have hr := e_473_8
  linear_combination hr

theorem publicBatchWrapper86_f5716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 39) = a (.wire 20 7) * a (.virt 3482) := by
  have c30273 := (publicBatchWrapper86_copies946 a h).2.1
  have c30274 := (publicBatchWrapper86_copies946 a h).2.2.1
  have c30275 := (publicBatchWrapper86_copies946 a h).2.2.2.1
  have e_473_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_9
  simp only [← c30273, ← c30274, ← c30275] at e_473_9
  have hr := e_473_9
  linear_combination hr

theorem publicBatchWrapper86_f5717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 43) = a (.wire 20 7) * a (.virt 3483) := by
  have c30276 := (publicBatchWrapper86_copies946 a h).2.2.2.2.1
  have c30277 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.1
  have c30278 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.1
  have e_473_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_10
  simp only [← c30276, ← c30277, ← c30278] at e_473_10
  have hr := e_473_10
  linear_combination hr

theorem publicBatchWrapper86_f5718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 47) = a (.wire 20 7) * a (.virt 3484) := by
  have c30279 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.1
  have c30280 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.1
  have c30281 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.1
  have e_473_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_11
  simp only [← c30279, ← c30280, ← c30281] at e_473_11
  have hr := e_473_11
  linear_combination hr

theorem publicBatchWrapper86_f5719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 51) = a (.wire 20 7) * a (.virt 3485) := by
  have c30282 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30283 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30284 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_12
  simp only [← c30282, ← c30283, ← c30284] at e_473_12
  have hr := e_473_12
  linear_combination hr

theorem publicBatchWrapper86_f5720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 55) = a (.wire 20 7) * a (.virt 3486) := by
  have c30285 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30286 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30287 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_13
  simp only [← c30285, ← c30286, ← c30287] at e_473_13
  have hr := e_473_13
  linear_combination hr

theorem publicBatchWrapper86_f5721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 59) = a (.wire 20 7) * a (.virt 3487) := by
  have c30288 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30289 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30290 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_14
  simp only [← c30288, ← c30289, ← c30290] at e_473_14
  have hr := e_473_14
  linear_combination hr

theorem publicBatchWrapper86_f5722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 63) = a (.wire 20 7) * a (.virt 3488) := by
  have c30291 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30292 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30293 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_15
  simp only [← c30291, ← c30292, ← c30293] at e_473_15
  have hr := e_473_15
  linear_combination hr

theorem publicBatchWrapper86_f5723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 67) = a (.wire 20 7) * a (.virt 3489) := by
  have c30294 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30295 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30296 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_16
  simp only [← c30294, ← c30295, ← c30296] at e_473_16
  have hr := e_473_16
  linear_combination hr

theorem publicBatchWrapper86_f5724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 71) = a (.wire 20 7) * a (.virt 3490) := by
  have c30297 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30298 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30299 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_17
  simp only [← c30297, ← c30298, ← c30299] at e_473_17
  have hr := e_473_17
  linear_combination hr

theorem publicBatchWrapper86_f5725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 75) = a (.wire 20 7) * a (.virt 3491) := by
  have c30300 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30301 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30302 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_473_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_18
  simp only [← c30300, ← c30301, ← c30302] at e_473_18
  have hr := e_473_18
  linear_combination hr

theorem publicBatchWrapper86_f5726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 473 79) = a (.wire 20 7) * a (.virt 3492) := by
  have c30303 := (publicBatchWrapper86_copies946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30304 := (publicBatchWrapper86_copies947 a h).1
  have c30305 := (publicBatchWrapper86_copies947 a h).2.1
  have e_473_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row473 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_473_19
  simp only [← c30303, ← c30304, ← c30305] at e_473_19
  have hr := e_473_19
  linear_combination hr

theorem publicBatchWrapper86_f5727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 3) = a (.wire 20 7) * a (.virt 3493) := by
  have c30306 := (publicBatchWrapper86_copies947 a h).2.2.1
  have c30307 := (publicBatchWrapper86_copies947 a h).2.2.2.1
  have c30308 := (publicBatchWrapper86_copies947 a h).2.2.2.2.1
  have e_474_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_0
  simp only [← c30306, ← c30307, ← c30308] at e_474_0
  have hr := e_474_0
  linear_combination hr

theorem publicBatchWrapper86_f5728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 7) = a (.wire 20 7) * a (.virt 3494) := by
  have c30309 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.1
  have c30310 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.1
  have c30311 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.1
  have e_474_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_1
  simp only [← c30309, ← c30310, ← c30311] at e_474_1
  have hr := e_474_1
  linear_combination hr

theorem publicBatchWrapper86_f5729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 11) = a (.wire 20 7) * a (.virt 3495) := by
  have c30312 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.1
  have c30313 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.1
  have c30314 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_474_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_2
  simp only [← c30312, ← c30313, ← c30314] at e_474_2
  have hr := e_474_2
  linear_combination hr

theorem publicBatchWrapper86_f5730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 15) = a (.wire 20 7) * a (.virt 3496) := by
  have c30315 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30316 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30317 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_3
  simp only [← c30315, ← c30316, ← c30317] at e_474_3
  have hr := e_474_3
  linear_combination hr

theorem publicBatchWrapper86_f5731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 19) = a (.wire 20 7) * a (.virt 3497) := by
  have c30318 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30319 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30320 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_4
  simp only [← c30318, ← c30319, ← c30320] at e_474_4
  have hr := e_474_4
  linear_combination hr

theorem publicBatchWrapper86_f5732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 23) = a (.wire 20 7) * a (.virt 3498) := by
  have c30321 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30322 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30323 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_5
  simp only [← c30321, ← c30322, ← c30323] at e_474_5
  have hr := e_474_5
  linear_combination hr

theorem publicBatchWrapper86_f5733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 27) = a (.wire 20 7) * a (.virt 3499) := by
  have c30324 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30325 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30326 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_6
  simp only [← c30324, ← c30325, ← c30326] at e_474_6
  have hr := e_474_6
  linear_combination hr

theorem publicBatchWrapper86_f5734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 31) = a (.wire 20 7) * a (.virt 3500) := by
  have c30327 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30328 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30329 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_7
  simp only [← c30327, ← c30328, ← c30329] at e_474_7
  have hr := e_474_7
  linear_combination hr

theorem publicBatchWrapper86_f5735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 35) = a (.wire 20 7) * a (.virt 3501) := by
  have c30330 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30331 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30332 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_8
  simp only [← c30330, ← c30331, ← c30332] at e_474_8
  have hr := e_474_8
  linear_combination hr

theorem publicBatchWrapper86_f5736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 39) = a (.wire 20 7) * a (.virt 3502) := by
  have c30333 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30334 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30335 := (publicBatchWrapper86_copies947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_474_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_9
  simp only [← c30333, ← c30334, ← c30335] at e_474_9
  have hr := e_474_9
  linear_combination hr

theorem publicBatchWrapper86_f5737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 43) = a (.wire 20 7) * a (.virt 3503) := by
  have c30336 := (publicBatchWrapper86_copies948 a h).1
  have c30337 := (publicBatchWrapper86_copies948 a h).2.1
  have c30338 := (publicBatchWrapper86_copies948 a h).2.2.1
  have e_474_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_10
  simp only [← c30336, ← c30337, ← c30338] at e_474_10
  have hr := e_474_10
  linear_combination hr

theorem publicBatchWrapper86_f5738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 47) = a (.wire 20 7) * a (.virt 3504) := by
  have c30339 := (publicBatchWrapper86_copies948 a h).2.2.2.1
  have c30340 := (publicBatchWrapper86_copies948 a h).2.2.2.2.1
  have c30341 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.1
  have e_474_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_11
  simp only [← c30339, ← c30340, ← c30341] at e_474_11
  have hr := e_474_11
  linear_combination hr

theorem publicBatchWrapper86_f5739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 51) = a (.wire 20 7) * a (.virt 3505) := by
  have c30342 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.1
  have c30343 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.1
  have c30344 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.1
  have e_474_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_12
  simp only [← c30342, ← c30343, ← c30344] at e_474_12
  have hr := e_474_12
  linear_combination hr

theorem publicBatchWrapper86_f5740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 55) = a (.wire 20 7) * a (.virt 3506) := by
  have c30345 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.1
  have c30346 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30347 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_13
  simp only [← c30345, ← c30346, ← c30347] at e_474_13
  have hr := e_474_13
  linear_combination hr

theorem publicBatchWrapper86_f5741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 59) = a (.wire 20 7) * a (.virt 3507) := by
  have c30348 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30349 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30350 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_14
  simp only [← c30348, ← c30349, ← c30350] at e_474_14
  have hr := e_474_14
  linear_combination hr

theorem publicBatchWrapper86_f5742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 63) = a (.wire 20 7) * a (.virt 3508) := by
  have c30351 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30352 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30353 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_15
  simp only [← c30351, ← c30352, ← c30353] at e_474_15
  have hr := e_474_15
  linear_combination hr

theorem publicBatchWrapper86_f5743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 67) = a (.wire 20 7) * a (.virt 3509) := by
  have c30354 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30355 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30356 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_16
  simp only [← c30354, ← c30355, ← c30356] at e_474_16
  have hr := e_474_16
  linear_combination hr

theorem publicBatchWrapper86_f5744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 71) = a (.wire 20 7) * a (.virt 3510) := by
  have c30357 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30358 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30359 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_17
  simp only [← c30357, ← c30358, ← c30359] at e_474_17
  have hr := e_474_17
  linear_combination hr

theorem publicBatchWrapper86_f5745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 75) = a (.wire 20 7) * a (.virt 3511) := by
  have c30360 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30361 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30362 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_18
  simp only [← c30360, ← c30361, ← c30362] at e_474_18
  have hr := e_474_18
  linear_combination hr

theorem publicBatchWrapper86_f5746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 474 79) = a (.wire 20 7) * a (.virt 3512) := by
  have c30363 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30364 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30365 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_474_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row474 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_474_19
  simp only [← c30363, ← c30364, ← c30365] at e_474_19
  have hr := e_474_19
  linear_combination hr

theorem publicBatchWrapper86_f5747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 3) = a (.wire 20 7) * a (.virt 3513) := by
  have c30366 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30367 := (publicBatchWrapper86_copies948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30368 := (publicBatchWrapper86_copies949 a h).1
  have e_475_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_0
  simp only [← c30366, ← c30367, ← c30368] at e_475_0
  have hr := e_475_0
  linear_combination hr

theorem publicBatchWrapper86_f5748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 7) = a (.wire 20 7) * a (.virt 3514) := by
  have c30369 := (publicBatchWrapper86_copies949 a h).2.1
  have c30370 := (publicBatchWrapper86_copies949 a h).2.2.1
  have c30371 := (publicBatchWrapper86_copies949 a h).2.2.2.1
  have e_475_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_1
  simp only [← c30369, ← c30370, ← c30371] at e_475_1
  have hr := e_475_1
  linear_combination hr

theorem publicBatchWrapper86_f5749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 11) = a (.wire 20 7) * a (.virt 3515) := by
  have c30372 := (publicBatchWrapper86_copies949 a h).2.2.2.2.1
  have c30373 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.1
  have c30374 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.1
  have e_475_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_2
  simp only [← c30372, ← c30373, ← c30374] at e_475_2
  have hr := e_475_2
  linear_combination hr

theorem publicBatchWrapper86_f5750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 15) = a (.wire 20 7) * a (.virt 3516) := by
  have c30375 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.1
  have c30376 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.1
  have c30377 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.1
  have e_475_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_3
  simp only [← c30375, ← c30376, ← c30377] at e_475_3
  have hr := e_475_3
  linear_combination hr

theorem publicBatchWrapper86_f5751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 19) = a (.wire 20 7) * a (.virt 3517) := by
  have c30378 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30379 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30380 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_4
  simp only [← c30378, ← c30379, ← c30380] at e_475_4
  have hr := e_475_4
  linear_combination hr

theorem publicBatchWrapper86_f5752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 23) = a (.wire 20 7) * a (.virt 3518) := by
  have c30381 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30382 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30383 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_5
  simp only [← c30381, ← c30382, ← c30383] at e_475_5
  have hr := e_475_5
  linear_combination hr

theorem publicBatchWrapper86_f5753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 27) = a (.wire 20 7) * a (.virt 3519) := by
  have c30384 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30385 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30386 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_6
  simp only [← c30384, ← c30385, ← c30386] at e_475_6
  have hr := e_475_6
  linear_combination hr

theorem publicBatchWrapper86_f5754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 31) = a (.wire 20 7) * a (.virt 3520) := by
  have c30387 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30388 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30389 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_7
  simp only [← c30387, ← c30388, ← c30389] at e_475_7
  have hr := e_475_7
  linear_combination hr

theorem publicBatchWrapper86_f5755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 35) = a (.wire 20 7) * a (.virt 3521) := by
  have c30390 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30391 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30392 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_8
  simp only [← c30390, ← c30391, ← c30392] at e_475_8
  have hr := e_475_8
  linear_combination hr

theorem publicBatchWrapper86_f5756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 39) = a (.wire 20 7) * a (.virt 3522) := by
  have c30393 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30394 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30395 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_9
  simp only [← c30393, ← c30394, ← c30395] at e_475_9
  have hr := e_475_9
  linear_combination hr

theorem publicBatchWrapper86_f5757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 43) = a (.wire 20 7) * a (.virt 3523) := by
  have c30396 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30397 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30398 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_10
  simp only [← c30396, ← c30397, ← c30398] at e_475_10
  have hr := e_475_10
  linear_combination hr

theorem publicBatchWrapper86_f5758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 47) = a (.wire 20 7) * a (.virt 3524) := by
  have c30399 := (publicBatchWrapper86_copies949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30400 := (publicBatchWrapper86_copies950 a h).1
  have c30401 := (publicBatchWrapper86_copies950 a h).2.1
  have e_475_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_11
  simp only [← c30399, ← c30400, ← c30401] at e_475_11
  have hr := e_475_11
  linear_combination hr

theorem publicBatchWrapper86_f5759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 51) = a (.wire 20 7) * a (.virt 3525) := by
  have c30402 := (publicBatchWrapper86_copies950 a h).2.2.1
  have c30403 := (publicBatchWrapper86_copies950 a h).2.2.2.1
  have c30404 := (publicBatchWrapper86_copies950 a h).2.2.2.2.1
  have e_475_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_12
  simp only [← c30402, ← c30403, ← c30404] at e_475_12
  have hr := e_475_12
  linear_combination hr

theorem publicBatchWrapper86_f5760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 55) = a (.wire 20 7) * a (.virt 3526) := by
  have c30405 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.1
  have c30406 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.1
  have c30407 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.1
  have e_475_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_13
  simp only [← c30405, ← c30406, ← c30407] at e_475_13
  have hr := e_475_13
  linear_combination hr

theorem publicBatchWrapper86_f5761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 59) = a (.wire 20 7) * a (.virt 3527) := by
  have c30408 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.1
  have c30409 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.1
  have c30410 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_475_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_14
  simp only [← c30408, ← c30409, ← c30410] at e_475_14
  have hr := e_475_14
  linear_combination hr

theorem publicBatchWrapper86_f5762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 63) = a (.wire 20 7) * a (.virt 3528) := by
  have c30411 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30412 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30413 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_15
  simp only [← c30411, ← c30412, ← c30413] at e_475_15
  have hr := e_475_15
  linear_combination hr

theorem publicBatchWrapper86_f5763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 67) = a (.wire 20 7) * a (.virt 3529) := by
  have c30414 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30415 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30416 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_16
  simp only [← c30414, ← c30415, ← c30416] at e_475_16
  have hr := e_475_16
  linear_combination hr

theorem publicBatchWrapper86_f5764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 71) = a (.wire 20 7) * a (.virt 3530) := by
  have c30417 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30418 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30419 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_17
  simp only [← c30417, ← c30418, ← c30419] at e_475_17
  have hr := e_475_17
  linear_combination hr

theorem publicBatchWrapper86_f5765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 75) = a (.wire 20 7) * a (.virt 3531) := by
  have c30420 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30421 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30422 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_18
  simp only [← c30420, ← c30421, ← c30422] at e_475_18
  have hr := e_475_18
  linear_combination hr

theorem publicBatchWrapper86_f5766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 475 79) = a (.wire 20 7) * a (.virt 3532) := by
  have c30423 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30424 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30425 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_475_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row475 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_475_19
  simp only [← c30423, ← c30424, ← c30425] at e_475_19
  have hr := e_475_19
  linear_combination hr

theorem publicBatchWrapper86_f5767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 3) = a (.wire 20 7) * a (.virt 3533) := by
  have c30426 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30427 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30428 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_0
  simp only [← c30426, ← c30427, ← c30428] at e_476_0
  have hr := e_476_0
  linear_combination hr

theorem publicBatchWrapper86_f5768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 7) = a (.wire 20 7) * a (.virt 3534) := by
  have c30429 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30430 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30431 := (publicBatchWrapper86_copies950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_476_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_1
  simp only [← c30429, ← c30430, ← c30431] at e_476_1
  have hr := e_476_1
  linear_combination hr

theorem publicBatchWrapper86_f5769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 11) = a (.wire 20 7) * a (.virt 3535) := by
  have c30432 := (publicBatchWrapper86_copies951 a h).1
  have c30433 := (publicBatchWrapper86_copies951 a h).2.1
  have c30434 := (publicBatchWrapper86_copies951 a h).2.2.1
  have e_476_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_2
  simp only [← c30432, ← c30433, ← c30434] at e_476_2
  have hr := e_476_2
  linear_combination hr

theorem publicBatchWrapper86_f5770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 15) = a (.wire 20 7) * a (.virt 3536) := by
  have c30435 := (publicBatchWrapper86_copies951 a h).2.2.2.1
  have c30436 := (publicBatchWrapper86_copies951 a h).2.2.2.2.1
  have c30437 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.1
  have e_476_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_3
  simp only [← c30435, ← c30436, ← c30437] at e_476_3
  have hr := e_476_3
  linear_combination hr

theorem publicBatchWrapper86_f5771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 19) = a (.wire 20 7) * a (.virt 3537) := by
  have c30438 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.1
  have c30439 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.1
  have c30440 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.1
  have e_476_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_4
  simp only [← c30438, ← c30439, ← c30440] at e_476_4
  have hr := e_476_4
  linear_combination hr

theorem publicBatchWrapper86_f5772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 23) = a (.wire 20 7) * a (.virt 3538) := by
  have c30441 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.1
  have c30442 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30443 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_5
  simp only [← c30441, ← c30442, ← c30443] at e_476_5
  have hr := e_476_5
  linear_combination hr

theorem publicBatchWrapper86_f5773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 27) = a (.wire 20 7) * a (.virt 3539) := by
  have c30444 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30445 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30446 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_6
  simp only [← c30444, ← c30445, ← c30446] at e_476_6
  have hr := e_476_6
  linear_combination hr

theorem publicBatchWrapper86_f5774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 31) = a (.wire 20 7) * a (.virt 3540) := by
  have c30447 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30448 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30449 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_7
  simp only [← c30447, ← c30448, ← c30449] at e_476_7
  have hr := e_476_7
  linear_combination hr

theorem publicBatchWrapper86_f5775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 35) = a (.wire 20 7) * a (.virt 3541) := by
  have c30450 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30451 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30452 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_8
  simp only [← c30450, ← c30451, ← c30452] at e_476_8
  have hr := e_476_8
  linear_combination hr

theorem publicBatchWrapper86_f5776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 39) = a (.wire 20 7) * a (.virt 3542) := by
  have c30453 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30454 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30455 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_9
  simp only [← c30453, ← c30454, ← c30455] at e_476_9
  have hr := e_476_9
  linear_combination hr

theorem publicBatchWrapper86_f5777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 43) = a (.wire 20 7) * a (.virt 3543) := by
  have c30456 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30457 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30458 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_10
  simp only [← c30456, ← c30457, ← c30458] at e_476_10
  have hr := e_476_10
  linear_combination hr

theorem publicBatchWrapper86_f5778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 47) = a (.wire 20 7) * a (.virt 3544) := by
  have c30459 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30460 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30461 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_11
  simp only [← c30459, ← c30460, ← c30461] at e_476_11
  have hr := e_476_11
  linear_combination hr

theorem publicBatchWrapper86_f5779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 51) = a (.wire 20 7) * a (.virt 3545) := by
  have c30462 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30463 := (publicBatchWrapper86_copies951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30464 := (publicBatchWrapper86_copies952 a h).1
  have e_476_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_12
  simp only [← c30462, ← c30463, ← c30464] at e_476_12
  have hr := e_476_12
  linear_combination hr

theorem publicBatchWrapper86_f5780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 55) = a (.wire 20 7) * a (.virt 3546) := by
  have c30465 := (publicBatchWrapper86_copies952 a h).2.1
  have c30466 := (publicBatchWrapper86_copies952 a h).2.2.1
  have c30467 := (publicBatchWrapper86_copies952 a h).2.2.2.1
  have e_476_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_13
  simp only [← c30465, ← c30466, ← c30467] at e_476_13
  have hr := e_476_13
  linear_combination hr

theorem publicBatchWrapper86_f5781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 59) = a (.wire 20 7) * a (.virt 3547) := by
  have c30468 := (publicBatchWrapper86_copies952 a h).2.2.2.2.1
  have c30469 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.1
  have c30470 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.1
  have e_476_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_14
  simp only [← c30468, ← c30469, ← c30470] at e_476_14
  have hr := e_476_14
  linear_combination hr

theorem publicBatchWrapper86_f5782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 63) = a (.wire 20 7) * a (.virt 3548) := by
  have c30471 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.1
  have c30472 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.1
  have c30473 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.1
  have e_476_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_15
  simp only [← c30471, ← c30472, ← c30473] at e_476_15
  have hr := e_476_15
  linear_combination hr

theorem publicBatchWrapper86_f5783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 67) = a (.wire 20 7) * a (.virt 3549) := by
  have c30474 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30475 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30476 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_16
  simp only [← c30474, ← c30475, ← c30476] at e_476_16
  have hr := e_476_16
  linear_combination hr

theorem publicBatchWrapper86_f5784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 71) = a (.wire 20 7) * a (.virt 3550) := by
  have c30477 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30478 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30479 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_17
  simp only [← c30477, ← c30478, ← c30479] at e_476_17
  have hr := e_476_17
  linear_combination hr

theorem publicBatchWrapper86_f5785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 75) = a (.wire 20 7) * a (.virt 3551) := by
  have c30480 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30481 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30482 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_18
  simp only [← c30480, ← c30481, ← c30482] at e_476_18
  have hr := e_476_18
  linear_combination hr

theorem publicBatchWrapper86_f5786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 476 79) = a (.wire 20 7) * a (.virt 3552) := by
  have c30483 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30484 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30485 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_476_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row476 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_476_19
  simp only [← c30483, ← c30484, ← c30485] at e_476_19
  have hr := e_476_19
  linear_combination hr

theorem publicBatchWrapper86_f5787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 3) = a (.wire 20 7) * a (.virt 3553) := by
  have c30486 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30487 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30488 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_0
  simp only [← c30486, ← c30487, ← c30488] at e_477_0
  have hr := e_477_0
  linear_combination hr

theorem publicBatchWrapper86_f5788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 7) = a (.wire 20 7) * a (.virt 3554) := by
  have c30489 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30490 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30491 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_1
  simp only [← c30489, ← c30490, ← c30491] at e_477_1
  have hr := e_477_1
  linear_combination hr

theorem publicBatchWrapper86_f5789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 11) = a (.wire 20 7) * a (.virt 3555) := by
  have c30492 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30493 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30494 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_2
  simp only [← c30492, ← c30493, ← c30494] at e_477_2
  have hr := e_477_2
  linear_combination hr

theorem publicBatchWrapper86_f5790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 15) = a (.wire 20 7) * a (.virt 3556) := by
  have c30495 := (publicBatchWrapper86_copies952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30496 := (publicBatchWrapper86_copies953 a h).1
  have c30497 := (publicBatchWrapper86_copies953 a h).2.1
  have e_477_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_3
  simp only [← c30495, ← c30496, ← c30497] at e_477_3
  have hr := e_477_3
  linear_combination hr

theorem publicBatchWrapper86_f5791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 19) = a (.wire 20 7) * a (.virt 3557) := by
  have c30498 := (publicBatchWrapper86_copies953 a h).2.2.1
  have c30499 := (publicBatchWrapper86_copies953 a h).2.2.2.1
  have c30500 := (publicBatchWrapper86_copies953 a h).2.2.2.2.1
  have e_477_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_4
  simp only [← c30498, ← c30499, ← c30500] at e_477_4
  have hr := e_477_4
  linear_combination hr

theorem publicBatchWrapper86_f5792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 23) = a (.wire 20 7) * a (.virt 3558) := by
  have c30501 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.1
  have c30502 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.1
  have c30503 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.1
  have e_477_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_5
  simp only [← c30501, ← c30502, ← c30503] at e_477_5
  have hr := e_477_5
  linear_combination hr

theorem publicBatchWrapper86_f5793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 27) = a (.wire 20 7) * a (.virt 3559) := by
  have c30504 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.1
  have c30505 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.1
  have c30506 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_477_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_6
  simp only [← c30504, ← c30505, ← c30506] at e_477_6
  have hr := e_477_6
  linear_combination hr

theorem publicBatchWrapper86_f5794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 31) = a (.wire 20 7) * a (.virt 3560) := by
  have c30507 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30508 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30509 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_7
  simp only [← c30507, ← c30508, ← c30509] at e_477_7
  have hr := e_477_7
  linear_combination hr

theorem publicBatchWrapper86_f5795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 35) = a (.wire 20 7) * a (.virt 3561) := by
  have c30510 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30511 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30512 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_8
  simp only [← c30510, ← c30511, ← c30512] at e_477_8
  have hr := e_477_8
  linear_combination hr

theorem publicBatchWrapper86_f5796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 39) = a (.wire 20 7) * a (.virt 3562) := by
  have c30513 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30514 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30515 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_9
  simp only [← c30513, ← c30514, ← c30515] at e_477_9
  have hr := e_477_9
  linear_combination hr

theorem publicBatchWrapper86_f5797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 43) = a (.wire 20 7) * a (.virt 3563) := by
  have c30516 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30517 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30518 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_10
  simp only [← c30516, ← c30517, ← c30518] at e_477_10
  have hr := e_477_10
  linear_combination hr

theorem publicBatchWrapper86_f5798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 47) = a (.wire 20 7) * a (.virt 3564) := by
  have c30519 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30520 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30521 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_11
  simp only [← c30519, ← c30520, ← c30521] at e_477_11
  have hr := e_477_11
  linear_combination hr

theorem publicBatchWrapper86_f5799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 51) = a (.wire 20 7) * a (.virt 3565) := by
  have c30522 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30523 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30524 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_12
  simp only [← c30522, ← c30523, ← c30524] at e_477_12
  have hr := e_477_12
  linear_combination hr

theorem publicBatchWrapper86_f5800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 55) = a (.wire 20 7) * a (.virt 3566) := by
  have c30525 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30526 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30527 := (publicBatchWrapper86_copies953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_477_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_13
  simp only [← c30525, ← c30526, ← c30527] at e_477_13
  have hr := e_477_13
  linear_combination hr

theorem publicBatchWrapper86_f5801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 59) = a (.wire 20 7) * a (.virt 3567) := by
  have c30528 := (publicBatchWrapper86_copies954 a h).1
  have c30529 := (publicBatchWrapper86_copies954 a h).2.1
  have c30530 := (publicBatchWrapper86_copies954 a h).2.2.1
  have e_477_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_14
  simp only [← c30528, ← c30529, ← c30530] at e_477_14
  have hr := e_477_14
  linear_combination hr

theorem publicBatchWrapper86_f5802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 63) = a (.wire 20 7) * a (.virt 3568) := by
  have c30531 := (publicBatchWrapper86_copies954 a h).2.2.2.1
  have c30532 := (publicBatchWrapper86_copies954 a h).2.2.2.2.1
  have c30533 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.1
  have e_477_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_15
  simp only [← c30531, ← c30532, ← c30533] at e_477_15
  have hr := e_477_15
  linear_combination hr

theorem publicBatchWrapper86_f5803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 67) = a (.wire 20 7) * a (.virt 3569) := by
  have c30534 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.1
  have c30535 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.1
  have c30536 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.1
  have e_477_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_16
  simp only [← c30534, ← c30535, ← c30536] at e_477_16
  have hr := e_477_16
  linear_combination hr

theorem publicBatchWrapper86_f5804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 71) = a (.wire 20 43) * a (.virt 3610) := by
  have c30537 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.1
  have c30538 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30539 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_17
  simp only [← c30537, ← c30538, ← c30539] at e_477_17
  have hr := e_477_17
  linear_combination hr

theorem publicBatchWrapper86_f5805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 75) = a (.wire 20 43) * a (.virt 3611) := by
  have c30540 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30541 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30542 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_18
  simp only [← c30540, ← c30541, ← c30542] at e_477_18
  have hr := e_477_18
  linear_combination hr

theorem publicBatchWrapper86_f5806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 477 79) = a (.wire 20 43) * a (.virt 3612) := by
  have c30543 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30544 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30545 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_477_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row477 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_477_19
  simp only [← c30543, ← c30544, ← c30545] at e_477_19
  have hr := e_477_19
  linear_combination hr

theorem publicBatchWrapper86_f5807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 3) = a (.wire 20 43) * a (.virt 3613) := by
  have c30546 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30547 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30548 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_0
  simp only [← c30546, ← c30547, ← c30548] at e_478_0
  have hr := e_478_0
  linear_combination hr

theorem publicBatchWrapper86_f5808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 7) = a (.wire 20 43) * a (.virt 3614) := by
  have c30549 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30550 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30551 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_1
  simp only [← c30549, ← c30550, ← c30551] at e_478_1
  have hr := e_478_1
  linear_combination hr

theorem publicBatchWrapper86_f5809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 11) = a (.wire 20 43) * a (.virt 3615) := by
  have c30552 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30553 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30554 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_2
  simp only [← c30552, ← c30553, ← c30554] at e_478_2
  have hr := e_478_2
  linear_combination hr

theorem publicBatchWrapper86_f5810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 15) = a (.wire 20 43) * a (.virt 3616) := by
  have c30555 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30556 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30557 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_3
  simp only [← c30555, ← c30556, ← c30557] at e_478_3
  have hr := e_478_3
  linear_combination hr

theorem publicBatchWrapper86_f5811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 19) = a (.wire 20 43) * a (.virt 3617) := by
  have c30558 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30559 := (publicBatchWrapper86_copies954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30560 := (publicBatchWrapper86_copies955 a h).1
  have e_478_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_4
  simp only [← c30558, ← c30559, ← c30560] at e_478_4
  have hr := e_478_4
  linear_combination hr

theorem publicBatchWrapper86_f5812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 23) = a (.wire 20 43) * a (.virt 3618) := by
  have c30561 := (publicBatchWrapper86_copies955 a h).2.1
  have c30562 := (publicBatchWrapper86_copies955 a h).2.2.1
  have c30563 := (publicBatchWrapper86_copies955 a h).2.2.2.1
  have e_478_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_5
  simp only [← c30561, ← c30562, ← c30563] at e_478_5
  have hr := e_478_5
  linear_combination hr

theorem publicBatchWrapper86_f5813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 27) = a (.wire 20 43) * a (.virt 3619) := by
  have c30564 := (publicBatchWrapper86_copies955 a h).2.2.2.2.1
  have c30565 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.1
  have c30566 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.1
  have e_478_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_6
  simp only [← c30564, ← c30565, ← c30566] at e_478_6
  have hr := e_478_6
  linear_combination hr

theorem publicBatchWrapper86_f5814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 31) = a (.wire 20 43) * a (.virt 3620) := by
  have c30567 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.1
  have c30568 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.1
  have c30569 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.1
  have e_478_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_7
  simp only [← c30567, ← c30568, ← c30569] at e_478_7
  have hr := e_478_7
  linear_combination hr

theorem publicBatchWrapper86_f5815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 35) = a (.wire 20 43) * a (.virt 3621) := by
  have c30570 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30571 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30572 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_8
  simp only [← c30570, ← c30571, ← c30572] at e_478_8
  have hr := e_478_8
  linear_combination hr

theorem publicBatchWrapper86_f5816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 39) = a (.wire 20 43) * a (.virt 3622) := by
  have c30573 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30574 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30575 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_9
  simp only [← c30573, ← c30574, ← c30575] at e_478_9
  have hr := e_478_9
  linear_combination hr

theorem publicBatchWrapper86_f5817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 43) = a (.wire 20 43) * a (.virt 3623) := by
  have c30576 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30577 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30578 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_10
  simp only [← c30576, ← c30577, ← c30578] at e_478_10
  have hr := e_478_10
  linear_combination hr

theorem publicBatchWrapper86_f5818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 47) = a (.wire 20 43) * a (.virt 3624) := by
  have c30579 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30580 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30581 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_11
  simp only [← c30579, ← c30580, ← c30581] at e_478_11
  have hr := e_478_11
  linear_combination hr

theorem publicBatchWrapper86_f5819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 51) = a (.wire 20 43) * a (.virt 3625) := by
  have c30582 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30583 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30584 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_12
  simp only [← c30582, ← c30583, ← c30584] at e_478_12
  have hr := e_478_12
  linear_combination hr

theorem publicBatchWrapper86_f5820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 55) = a (.wire 20 43) * a (.virt 3626) := by
  have c30585 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30586 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30587 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_13
  simp only [← c30585, ← c30586, ← c30587] at e_478_13
  have hr := e_478_13
  linear_combination hr

theorem publicBatchWrapper86_f5821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 59) = a (.wire 20 43) * a (.virt 3627) := by
  have c30588 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30589 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30590 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_14
  simp only [← c30588, ← c30589, ← c30590] at e_478_14
  have hr := e_478_14
  linear_combination hr

theorem publicBatchWrapper86_f5822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 63) = a (.wire 20 43) * a (.virt 3628) := by
  have c30591 := (publicBatchWrapper86_copies955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30592 := (publicBatchWrapper86_copies956 a h).1
  have c30593 := (publicBatchWrapper86_copies956 a h).2.1
  have e_478_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_15
  simp only [← c30591, ← c30592, ← c30593] at e_478_15
  have hr := e_478_15
  linear_combination hr

theorem publicBatchWrapper86_f5823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 67) = a (.wire 20 43) * a (.virt 3629) := by
  have c30594 := (publicBatchWrapper86_copies956 a h).2.2.1
  have c30595 := (publicBatchWrapper86_copies956 a h).2.2.2.1
  have c30596 := (publicBatchWrapper86_copies956 a h).2.2.2.2.1
  have e_478_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_16
  simp only [← c30594, ← c30595, ← c30596] at e_478_16
  have hr := e_478_16
  linear_combination hr

theorem publicBatchWrapper86_f5824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 71) = a (.wire 20 43) * a (.virt 3630) := by
  have c30597 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.1
  have c30598 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.1
  have c30599 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.1
  have e_478_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_17
  simp only [← c30597, ← c30598, ← c30599] at e_478_17
  have hr := e_478_17
  linear_combination hr

theorem publicBatchWrapper86_f5825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 75) = a (.wire 20 43) * a (.virt 3631) := by
  have c30600 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.1
  have c30601 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.1
  have c30602 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_478_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_18
  simp only [← c30600, ← c30601, ← c30602] at e_478_18
  have hr := e_478_18
  linear_combination hr

end Plonky2Spec.Generated
