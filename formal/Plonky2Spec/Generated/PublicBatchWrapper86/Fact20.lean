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

theorem publicBatchWrapper86_f18826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 79) = a (.wire 69 11) * a (.virt 13400) := by
  have c69603 := (publicBatchWrapper86_copies2175 a h).2.2.2.1
  have c69604 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.1
  have c69605 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.1
  have e_1128_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_19
  simp only [← c69603, ← c69604, ← c69605] at e_1128_19
  have hr := e_1128_19
  linear_combination hr

theorem publicBatchWrapper86_f18827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 3) = a (.wire 69 11) * a (.virt 13401) := by
  have c69606 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.1
  have c69607 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.1
  have c69608 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.1
  have e_1129_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_0
  simp only [← c69606, ← c69607, ← c69608] at e_1129_0
  have hr := e_1129_0
  linear_combination hr

theorem publicBatchWrapper86_f18828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 7) = a (.wire 69 47) * a (.virt 13570) := by
  have c69609 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.1
  have c69610 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69611 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1129_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_1
  simp only [← c69609, ← c69610, ← c69611] at e_1129_1
  have hr := e_1129_1
  linear_combination hr

theorem publicBatchWrapper86_f18829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 11) = a (.wire 69 47) * a (.virt 13571) := by
  have c69612 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69613 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69614 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1129_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_2
  simp only [← c69612, ← c69613, ← c69614] at e_1129_2
  have hr := e_1129_2
  linear_combination hr

theorem publicBatchWrapper86_f18830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 15) = a (.wire 69 47) * a (.virt 13572) := by
  have c69615 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69616 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69617 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1129_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_3
  simp only [← c69615, ← c69616, ← c69617] at e_1129_3
  have hr := e_1129_3
  linear_combination hr

theorem publicBatchWrapper86_f18831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 19) = a (.wire 69 47) * a (.virt 13573) := by
  have c69618 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69619 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69620 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1129_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_4
  simp only [← c69618, ← c69619, ← c69620] at e_1129_4
  have hr := e_1129_4
  linear_combination hr

theorem publicBatchWrapper86_f18832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 23) = a (.wire 69 47) * a (.virt 13574) := by
  have c69621 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69622 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69623 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1129_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_5
  simp only [← c69621, ← c69622, ← c69623] at e_1129_5
  have hr := e_1129_5
  linear_combination hr

theorem publicBatchWrapper86_f18833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 27) = a (.wire 69 47) * a (.virt 13575) := by
  have c69624 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69625 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69626 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1129_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_6
  simp only [← c69624, ← c69625, ← c69626] at e_1129_6
  have hr := e_1129_6
  linear_combination hr

theorem publicBatchWrapper86_f18834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 31) = a (.wire 69 47) * a (.virt 13576) := by
  have c69627 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69628 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69629 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1129_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_7
  simp only [← c69627, ← c69628, ← c69629] at e_1129_7
  have hr := e_1129_7
  linear_combination hr

theorem publicBatchWrapper86_f18835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 35) = a (.wire 69 47) * a (.virt 13577) := by
  have c69630 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69631 := (publicBatchWrapper86_copies2175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69632 := (publicBatchWrapper86_copies2176 a h).1
  have e_1129_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_8
  simp only [← c69630, ← c69631, ← c69632] at e_1129_8
  have hr := e_1129_8
  linear_combination hr

theorem publicBatchWrapper86_f18836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 39) = a (.wire 69 47) * a (.virt 13578) := by
  have c69633 := (publicBatchWrapper86_copies2176 a h).2.1
  have c69634 := (publicBatchWrapper86_copies2176 a h).2.2.1
  have c69635 := (publicBatchWrapper86_copies2176 a h).2.2.2.1
  have e_1129_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_9
  simp only [← c69633, ← c69634, ← c69635] at e_1129_9
  have hr := e_1129_9
  linear_combination hr

theorem publicBatchWrapper86_f18837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 43) = a (.wire 69 47) * a (.virt 13579) := by
  have c69636 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.1
  have c69637 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.1
  have c69638 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.1
  have e_1129_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_10
  simp only [← c69636, ← c69637, ← c69638] at e_1129_10
  have hr := e_1129_10
  linear_combination hr

theorem publicBatchWrapper86_f18838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 47) = a (.wire 69 47) * a (.virt 13580) := by
  have c69639 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.1
  have c69640 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.1
  have c69641 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.1
  have e_1129_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_11
  simp only [← c69639, ← c69640, ← c69641] at e_1129_11
  have hr := e_1129_11
  linear_combination hr

theorem publicBatchWrapper86_f18839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 51) = a (.wire 69 47) * a (.virt 13581) := by
  have c69642 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69643 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69644 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1129_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_12
  simp only [← c69642, ← c69643, ← c69644] at e_1129_12
  have hr := e_1129_12
  linear_combination hr

theorem publicBatchWrapper86_f18840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 55) = a (.wire 69 47) * a (.virt 13582) := by
  have c69645 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69646 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69647 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1129_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_13
  simp only [← c69645, ← c69646, ← c69647] at e_1129_13
  have hr := e_1129_13
  linear_combination hr

theorem publicBatchWrapper86_f18841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 59) = a (.wire 69 47) * a (.virt 13583) := by
  have c69648 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69649 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69650 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1129_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_14
  simp only [← c69648, ← c69649, ← c69650] at e_1129_14
  have hr := e_1129_14
  linear_combination hr

theorem publicBatchWrapper86_f18842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 63) = a (.wire 69 47) * a (.virt 13584) := by
  have c69651 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69652 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69653 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1129_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_15
  simp only [← c69651, ← c69652, ← c69653] at e_1129_15
  have hr := e_1129_15
  linear_combination hr

theorem publicBatchWrapper86_f18843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 67) = a (.wire 69 47) * a (.virt 13585) := by
  have c69654 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69655 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69656 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1129_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_16
  simp only [← c69654, ← c69655, ← c69656] at e_1129_16
  have hr := e_1129_16
  linear_combination hr

theorem publicBatchWrapper86_f18844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 71) = a (.wire 69 47) * a (.virt 13586) := by
  have c69657 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69658 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69659 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1129_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_17
  simp only [← c69657, ← c69658, ← c69659] at e_1129_17
  have hr := e_1129_17
  linear_combination hr

theorem publicBatchWrapper86_f18845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 75) = a (.wire 69 47) * a (.virt 13587) := by
  have c69660 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69661 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69662 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1129_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_18
  simp only [← c69660, ← c69661, ← c69662] at e_1129_18
  have hr := e_1129_18
  linear_combination hr

theorem publicBatchWrapper86_f18846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1129 79) = a (.wire 69 47) * a (.virt 13588) := by
  have c69663 := (publicBatchWrapper86_copies2176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69664 := (publicBatchWrapper86_copies2177 a h).1
  have c69665 := (publicBatchWrapper86_copies2177 a h).2.1
  have e_1129_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1129_19
  simp only [← c69663, ← c69664, ← c69665] at e_1129_19
  have hr := e_1129_19
  linear_combination hr

theorem publicBatchWrapper86_f18847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 3) = a (.wire 69 47) * a (.virt 13589) := by
  have c69666 := (publicBatchWrapper86_copies2177 a h).2.2.1
  have c69667 := (publicBatchWrapper86_copies2177 a h).2.2.2.1
  have c69668 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.1
  have e_1130_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_0
  simp only [← c69666, ← c69667, ← c69668] at e_1130_0
  have hr := e_1130_0
  linear_combination hr

theorem publicBatchWrapper86_f18848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 7) = a (.wire 69 47) * a (.virt 13590) := by
  have c69669 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.1
  have c69670 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.1
  have c69671 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.1
  have e_1130_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_1
  simp only [← c69669, ← c69670, ← c69671] at e_1130_1
  have hr := e_1130_1
  linear_combination hr

theorem publicBatchWrapper86_f18849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 11) = a (.wire 69 47) * a (.virt 13591) := by
  have c69672 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.1
  have c69673 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.1
  have c69674 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1130_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_2
  simp only [← c69672, ← c69673, ← c69674] at e_1130_2
  have hr := e_1130_2
  linear_combination hr

theorem publicBatchWrapper86_f18850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 15) = a (.wire 69 47) * a (.virt 13592) := by
  have c69675 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69676 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69677 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1130_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_3
  simp only [← c69675, ← c69676, ← c69677] at e_1130_3
  have hr := e_1130_3
  linear_combination hr

theorem publicBatchWrapper86_f18851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 19) = a (.wire 69 47) * a (.virt 13593) := by
  have c69678 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69679 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69680 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1130_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_4
  simp only [← c69678, ← c69679, ← c69680] at e_1130_4
  have hr := e_1130_4
  linear_combination hr

theorem publicBatchWrapper86_f18852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 23) = a (.wire 69 47) * a (.virt 13594) := by
  have c69681 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69682 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69683 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1130_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_5
  simp only [← c69681, ← c69682, ← c69683] at e_1130_5
  have hr := e_1130_5
  linear_combination hr

theorem publicBatchWrapper86_f18853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 27) = a (.wire 69 47) * a (.virt 13595) := by
  have c69684 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69685 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69686 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1130_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_6
  simp only [← c69684, ← c69685, ← c69686] at e_1130_6
  have hr := e_1130_6
  linear_combination hr

theorem publicBatchWrapper86_f18854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 31) = a (.wire 69 47) * a (.virt 13596) := by
  have c69687 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69688 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69689 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1130_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_7
  simp only [← c69687, ← c69688, ← c69689] at e_1130_7
  have hr := e_1130_7
  linear_combination hr

theorem publicBatchWrapper86_f18855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 35) = a (.wire 69 47) * a (.virt 13597) := by
  have c69690 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69691 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69692 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1130_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_8
  simp only [← c69690, ← c69691, ← c69692] at e_1130_8
  have hr := e_1130_8
  linear_combination hr

theorem publicBatchWrapper86_f18856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 39) = a (.wire 69 47) * a (.virt 13598) := by
  have c69693 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69694 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69695 := (publicBatchWrapper86_copies2177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1130_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_9
  simp only [← c69693, ← c69694, ← c69695] at e_1130_9
  have hr := e_1130_9
  linear_combination hr

theorem publicBatchWrapper86_f18857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 43) = a (.wire 69 47) * a (.virt 13599) := by
  have c69696 := (publicBatchWrapper86_copies2178 a h).1
  have c69697 := (publicBatchWrapper86_copies2178 a h).2.1
  have c69698 := (publicBatchWrapper86_copies2178 a h).2.2.1
  have e_1130_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_10
  simp only [← c69696, ← c69697, ← c69698] at e_1130_10
  have hr := e_1130_10
  linear_combination hr

theorem publicBatchWrapper86_f18858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 47) = a (.wire 69 47) * a (.virt 13600) := by
  have c69699 := (publicBatchWrapper86_copies2178 a h).2.2.2.1
  have c69700 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.1
  have c69701 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.1
  have e_1130_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_11
  simp only [← c69699, ← c69700, ← c69701] at e_1130_11
  have hr := e_1130_11
  linear_combination hr

theorem publicBatchWrapper86_f18859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 51) = a (.wire 69 47) * a (.virt 13601) := by
  have c69702 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.1
  have c69703 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.1
  have c69704 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.1
  have e_1130_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_12
  simp only [← c69702, ← c69703, ← c69704] at e_1130_12
  have hr := e_1130_12
  linear_combination hr

theorem publicBatchWrapper86_f18860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 55) = a (.wire 71 3) * a (.virt 13770) := by
  have c69705 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.1
  have c69706 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69707 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1130_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_13
  simp only [← c69705, ← c69706, ← c69707] at e_1130_13
  have hr := e_1130_13
  linear_combination hr

theorem publicBatchWrapper86_f18861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 59) = a (.wire 71 3) * a (.virt 13771) := by
  have c69708 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69709 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69710 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1130_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_14
  simp only [← c69708, ← c69709, ← c69710] at e_1130_14
  have hr := e_1130_14
  linear_combination hr

theorem publicBatchWrapper86_f18862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 63) = a (.wire 71 3) * a (.virt 13772) := by
  have c69711 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69712 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69713 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1130_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_15
  simp only [← c69711, ← c69712, ← c69713] at e_1130_15
  have hr := e_1130_15
  linear_combination hr

theorem publicBatchWrapper86_f18863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 67) = a (.wire 71 3) * a (.virt 13773) := by
  have c69714 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69715 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69716 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1130_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_16
  simp only [← c69714, ← c69715, ← c69716] at e_1130_16
  have hr := e_1130_16
  linear_combination hr

theorem publicBatchWrapper86_f18864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 71) = a (.wire 71 3) * a (.virt 13774) := by
  have c69717 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69718 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69719 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1130_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_17
  simp only [← c69717, ← c69718, ← c69719] at e_1130_17
  have hr := e_1130_17
  linear_combination hr

theorem publicBatchWrapper86_f18865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 75) = a (.wire 71 3) * a (.virt 13775) := by
  have c69720 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69721 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69722 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1130_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_18
  simp only [← c69720, ← c69721, ← c69722] at e_1130_18
  have hr := e_1130_18
  linear_combination hr

theorem publicBatchWrapper86_f18866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1130 79) = a (.wire 71 3) * a (.virt 13776) := by
  have c69723 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69724 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69725 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1130_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1130_19
  simp only [← c69723, ← c69724, ← c69725] at e_1130_19
  have hr := e_1130_19
  linear_combination hr

theorem publicBatchWrapper86_f18867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 3) = a (.wire 71 3) * a (.virt 13777) := by
  have c69726 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69727 := (publicBatchWrapper86_copies2178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69728 := (publicBatchWrapper86_copies2179 a h).1
  have e_1131_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_0
  simp only [← c69726, ← c69727, ← c69728] at e_1131_0
  have hr := e_1131_0
  linear_combination hr

theorem publicBatchWrapper86_f18868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 7) = a (.wire 71 3) * a (.virt 13778) := by
  have c69729 := (publicBatchWrapper86_copies2179 a h).2.1
  have c69730 := (publicBatchWrapper86_copies2179 a h).2.2.1
  have c69731 := (publicBatchWrapper86_copies2179 a h).2.2.2.1
  have e_1131_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_1
  simp only [← c69729, ← c69730, ← c69731] at e_1131_1
  have hr := e_1131_1
  linear_combination hr

theorem publicBatchWrapper86_f18869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 11) = a (.wire 71 3) * a (.virt 13779) := by
  have c69732 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.1
  have c69733 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.1
  have c69734 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.1
  have e_1131_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_2
  simp only [← c69732, ← c69733, ← c69734] at e_1131_2
  have hr := e_1131_2
  linear_combination hr

theorem publicBatchWrapper86_f18870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 15) = a (.wire 71 3) * a (.virt 13780) := by
  have c69735 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.1
  have c69736 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.1
  have c69737 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.1
  have e_1131_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_3
  simp only [← c69735, ← c69736, ← c69737] at e_1131_3
  have hr := e_1131_3
  linear_combination hr

theorem publicBatchWrapper86_f18871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 19) = a (.wire 71 3) * a (.virt 13781) := by
  have c69738 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69739 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69740 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1131_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_4
  simp only [← c69738, ← c69739, ← c69740] at e_1131_4
  have hr := e_1131_4
  linear_combination hr

theorem publicBatchWrapper86_f18872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 23) = a (.wire 71 3) * a (.virt 13782) := by
  have c69741 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69742 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69743 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1131_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_5
  simp only [← c69741, ← c69742, ← c69743] at e_1131_5
  have hr := e_1131_5
  linear_combination hr

theorem publicBatchWrapper86_f18873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 27) = a (.wire 71 3) * a (.virt 13783) := by
  have c69744 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69745 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69746 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1131_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_6
  simp only [← c69744, ← c69745, ← c69746] at e_1131_6
  have hr := e_1131_6
  linear_combination hr

theorem publicBatchWrapper86_f18874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 31) = a (.wire 71 3) * a (.virt 13784) := by
  have c69747 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69748 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69749 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1131_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_7
  simp only [← c69747, ← c69748, ← c69749] at e_1131_7
  have hr := e_1131_7
  linear_combination hr

theorem publicBatchWrapper86_f18875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 35) = a (.wire 71 3) * a (.virt 13785) := by
  have c69750 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69751 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69752 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1131_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_8
  simp only [← c69750, ← c69751, ← c69752] at e_1131_8
  have hr := e_1131_8
  linear_combination hr

theorem publicBatchWrapper86_f18876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 39) = a (.wire 71 3) * a (.virt 13786) := by
  have c69753 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69754 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69755 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1131_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_9
  simp only [← c69753, ← c69754, ← c69755] at e_1131_9
  have hr := e_1131_9
  linear_combination hr

theorem publicBatchWrapper86_f18877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 43) = a (.wire 71 3) * a (.virt 13787) := by
  have c69756 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69757 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69758 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1131_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_10
  simp only [← c69756, ← c69757, ← c69758] at e_1131_10
  have hr := e_1131_10
  linear_combination hr

theorem publicBatchWrapper86_f18878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 47) = a (.wire 71 3) * a (.virt 13788) := by
  have c69759 := (publicBatchWrapper86_copies2179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69760 := (publicBatchWrapper86_copies2180 a h).1
  have c69761 := (publicBatchWrapper86_copies2180 a h).2.1
  have e_1131_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_11
  simp only [← c69759, ← c69760, ← c69761] at e_1131_11
  have hr := e_1131_11
  linear_combination hr

theorem publicBatchWrapper86_f18879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 51) = a (.wire 71 3) * a (.virt 13789) := by
  have c69762 := (publicBatchWrapper86_copies2180 a h).2.2.1
  have c69763 := (publicBatchWrapper86_copies2180 a h).2.2.2.1
  have c69764 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.1
  have e_1131_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_12
  simp only [← c69762, ← c69763, ← c69764] at e_1131_12
  have hr := e_1131_12
  linear_combination hr

theorem publicBatchWrapper86_f18880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 55) = a (.wire 71 3) * a (.virt 13790) := by
  have c69765 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.1
  have c69766 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.1
  have c69767 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.1
  have e_1131_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_13
  simp only [← c69765, ← c69766, ← c69767] at e_1131_13
  have hr := e_1131_13
  linear_combination hr

theorem publicBatchWrapper86_f18881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 59) = a (.wire 71 3) * a (.virt 13791) := by
  have c69768 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.1
  have c69769 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.1
  have c69770 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1131_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_14
  simp only [← c69768, ← c69769, ← c69770] at e_1131_14
  have hr := e_1131_14
  linear_combination hr

theorem publicBatchWrapper86_f18882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 63) = a (.wire 71 3) * a (.virt 13792) := by
  have c69771 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69772 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69773 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1131_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_15
  simp only [← c69771, ← c69772, ← c69773] at e_1131_15
  have hr := e_1131_15
  linear_combination hr

theorem publicBatchWrapper86_f18883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 67) = a (.wire 71 3) * a (.virt 13793) := by
  have c69774 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69775 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69776 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1131_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_16
  simp only [← c69774, ← c69775, ← c69776] at e_1131_16
  have hr := e_1131_16
  linear_combination hr

theorem publicBatchWrapper86_f18884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 71) = a (.wire 71 3) * a (.virt 13794) := by
  have c69777 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69778 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69779 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1131_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_17
  simp only [← c69777, ← c69778, ← c69779] at e_1131_17
  have hr := e_1131_17
  linear_combination hr

theorem publicBatchWrapper86_f18885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 75) = a (.wire 71 3) * a (.virt 13795) := by
  have c69780 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69781 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69782 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1131_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_18
  simp only [← c69780, ← c69781, ← c69782] at e_1131_18
  have hr := e_1131_18
  linear_combination hr

theorem publicBatchWrapper86_f18886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1131 79) = a (.wire 71 3) * a (.virt 13796) := by
  have c69783 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69784 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69785 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1131_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1131_19
  simp only [← c69783, ← c69784, ← c69785] at e_1131_19
  have hr := e_1131_19
  linear_combination hr

theorem publicBatchWrapper86_f18887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 3) = a (.wire 71 3) * a (.virt 13797) := by
  have c69786 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69787 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69788 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1132_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_0
  simp only [← c69786, ← c69787, ← c69788] at e_1132_0
  have hr := e_1132_0
  linear_combination hr

theorem publicBatchWrapper86_f18888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 7) = a (.wire 71 3) * a (.virt 13798) := by
  have c69789 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69790 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69791 := (publicBatchWrapper86_copies2180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1132_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_1
  simp only [← c69789, ← c69790, ← c69791] at e_1132_1
  have hr := e_1132_1
  linear_combination hr

theorem publicBatchWrapper86_f18889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 11) = a (.wire 71 3) * a (.virt 13799) := by
  have c69792 := (publicBatchWrapper86_copies2181 a h).1
  have c69793 := (publicBatchWrapper86_copies2181 a h).2.1
  have c69794 := (publicBatchWrapper86_copies2181 a h).2.2.1
  have e_1132_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_2
  simp only [← c69792, ← c69793, ← c69794] at e_1132_2
  have hr := e_1132_2
  linear_combination hr

theorem publicBatchWrapper86_f18890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 15) = a (.wire 71 3) * a (.virt 13800) := by
  have c69795 := (publicBatchWrapper86_copies2181 a h).2.2.2.1
  have c69796 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.1
  have c69797 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.1
  have e_1132_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_3
  simp only [← c69795, ← c69796, ← c69797] at e_1132_3
  have hr := e_1132_3
  linear_combination hr

theorem publicBatchWrapper86_f18891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 19) = a (.wire 71 3) * a (.virt 13801) := by
  have c69798 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.1
  have c69799 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.1
  have c69800 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.1
  have e_1132_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_4
  simp only [← c69798, ← c69799, ← c69800] at e_1132_4
  have hr := e_1132_4
  linear_combination hr

theorem publicBatchWrapper86_f18892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 23) = a (.wire 71 39) * a (.virt 13970) := by
  have c69801 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.1
  have c69802 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69803 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1132_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_5
  simp only [← c69801, ← c69802, ← c69803] at e_1132_5
  have hr := e_1132_5
  linear_combination hr

theorem publicBatchWrapper86_f18893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 27) = a (.wire 71 39) * a (.virt 13971) := by
  have c69804 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69805 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69806 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1132_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_6
  simp only [← c69804, ← c69805, ← c69806] at e_1132_6
  have hr := e_1132_6
  linear_combination hr

theorem publicBatchWrapper86_f18894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 31) = a (.wire 71 39) * a (.virt 13972) := by
  have c69807 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69808 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69809 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1132_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_7
  simp only [← c69807, ← c69808, ← c69809] at e_1132_7
  have hr := e_1132_7
  linear_combination hr

theorem publicBatchWrapper86_f18895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 35) = a (.wire 71 39) * a (.virt 13973) := by
  have c69810 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69811 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69812 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1132_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_8
  simp only [← c69810, ← c69811, ← c69812] at e_1132_8
  have hr := e_1132_8
  linear_combination hr

theorem publicBatchWrapper86_f18896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 39) = a (.wire 71 39) * a (.virt 13974) := by
  have c69813 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69814 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69815 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1132_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_9
  simp only [← c69813, ← c69814, ← c69815] at e_1132_9
  have hr := e_1132_9
  linear_combination hr

theorem publicBatchWrapper86_f18897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 43) = a (.wire 71 39) * a (.virt 13975) := by
  have c69816 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69817 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69818 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1132_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_10
  simp only [← c69816, ← c69817, ← c69818] at e_1132_10
  have hr := e_1132_10
  linear_combination hr

theorem publicBatchWrapper86_f18898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 47) = a (.wire 71 39) * a (.virt 13976) := by
  have c69819 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69820 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69821 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1132_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_11
  simp only [← c69819, ← c69820, ← c69821] at e_1132_11
  have hr := e_1132_11
  linear_combination hr

theorem publicBatchWrapper86_f18899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 51) = a (.wire 71 39) * a (.virt 13977) := by
  have c69822 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69823 := (publicBatchWrapper86_copies2181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69824 := (publicBatchWrapper86_copies2182 a h).1
  have e_1132_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_12
  simp only [← c69822, ← c69823, ← c69824] at e_1132_12
  have hr := e_1132_12
  linear_combination hr

theorem publicBatchWrapper86_f18900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 55) = a (.wire 71 39) * a (.virt 13978) := by
  have c69825 := (publicBatchWrapper86_copies2182 a h).2.1
  have c69826 := (publicBatchWrapper86_copies2182 a h).2.2.1
  have c69827 := (publicBatchWrapper86_copies2182 a h).2.2.2.1
  have e_1132_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_13
  simp only [← c69825, ← c69826, ← c69827] at e_1132_13
  have hr := e_1132_13
  linear_combination hr

theorem publicBatchWrapper86_f18901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 59) = a (.wire 71 39) * a (.virt 13979) := by
  have c69828 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.1
  have c69829 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.1
  have c69830 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.1
  have e_1132_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_14
  simp only [← c69828, ← c69829, ← c69830] at e_1132_14
  have hr := e_1132_14
  linear_combination hr

theorem publicBatchWrapper86_f18902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 63) = a (.wire 71 39) * a (.virt 13980) := by
  have c69831 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.1
  have c69832 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.1
  have c69833 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.1
  have e_1132_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_15
  simp only [← c69831, ← c69832, ← c69833] at e_1132_15
  have hr := e_1132_15
  linear_combination hr

theorem publicBatchWrapper86_f18903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 67) = a (.wire 71 39) * a (.virt 13981) := by
  have c69834 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69835 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69836 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1132_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_16
  simp only [← c69834, ← c69835, ← c69836] at e_1132_16
  have hr := e_1132_16
  linear_combination hr

theorem publicBatchWrapper86_f18904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 71) = a (.wire 71 39) * a (.virt 13982) := by
  have c69837 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69838 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69839 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1132_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_17
  simp only [← c69837, ← c69838, ← c69839] at e_1132_17
  have hr := e_1132_17
  linear_combination hr

theorem publicBatchWrapper86_f18905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 75) = a (.wire 71 39) * a (.virt 13983) := by
  have c69840 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69841 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69842 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1132_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_18
  simp only [← c69840, ← c69841, ← c69842] at e_1132_18
  have hr := e_1132_18
  linear_combination hr

theorem publicBatchWrapper86_f18906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1132 79) = a (.wire 71 39) * a (.virt 13984) := by
  have c69843 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69844 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69845 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1132_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1132_19
  simp only [← c69843, ← c69844, ← c69845] at e_1132_19
  have hr := e_1132_19
  linear_combination hr

theorem publicBatchWrapper86_f18907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 3) = a (.wire 71 39) * a (.virt 13985) := by
  have c69846 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69847 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69848 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1133_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_0
  simp only [← c69846, ← c69847, ← c69848] at e_1133_0
  have hr := e_1133_0
  linear_combination hr

theorem publicBatchWrapper86_f18908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 7) = a (.wire 71 39) * a (.virt 13986) := by
  have c69849 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69850 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69851 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1133_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_1
  simp only [← c69849, ← c69850, ← c69851] at e_1133_1
  have hr := e_1133_1
  linear_combination hr

theorem publicBatchWrapper86_f18909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 11) = a (.wire 71 39) * a (.virt 13987) := by
  have c69852 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69853 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69854 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1133_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_2
  simp only [← c69852, ← c69853, ← c69854] at e_1133_2
  have hr := e_1133_2
  linear_combination hr

theorem publicBatchWrapper86_f18910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 15) = a (.wire 71 39) * a (.virt 13988) := by
  have c69855 := (publicBatchWrapper86_copies2182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69856 := (publicBatchWrapper86_copies2183 a h).1
  have c69857 := (publicBatchWrapper86_copies2183 a h).2.1
  have e_1133_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_3
  simp only [← c69855, ← c69856, ← c69857] at e_1133_3
  have hr := e_1133_3
  linear_combination hr

theorem publicBatchWrapper86_f18911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 19) = a (.wire 71 39) * a (.virt 13989) := by
  have c69858 := (publicBatchWrapper86_copies2183 a h).2.2.1
  have c69859 := (publicBatchWrapper86_copies2183 a h).2.2.2.1
  have c69860 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.1
  have e_1133_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_4
  simp only [← c69858, ← c69859, ← c69860] at e_1133_4
  have hr := e_1133_4
  linear_combination hr

theorem publicBatchWrapper86_f18912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 23) = a (.wire 71 39) * a (.virt 13990) := by
  have c69861 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.1
  have c69862 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.1
  have c69863 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.1
  have e_1133_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_5
  simp only [← c69861, ← c69862, ← c69863] at e_1133_5
  have hr := e_1133_5
  linear_combination hr

theorem publicBatchWrapper86_f18913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 27) = a (.wire 71 39) * a (.virt 13991) := by
  have c69864 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.1
  have c69865 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.1
  have c69866 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1133_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_6
  simp only [← c69864, ← c69865, ← c69866] at e_1133_6
  have hr := e_1133_6
  linear_combination hr

theorem publicBatchWrapper86_f18914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 31) = a (.wire 71 39) * a (.virt 13992) := by
  have c69867 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69868 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69869 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1133_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_7
  simp only [← c69867, ← c69868, ← c69869] at e_1133_7
  have hr := e_1133_7
  linear_combination hr

theorem publicBatchWrapper86_f18915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 35) = a (.wire 71 39) * a (.virt 13993) := by
  have c69870 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69871 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69872 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1133_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_8
  simp only [← c69870, ← c69871, ← c69872] at e_1133_8
  have hr := e_1133_8
  linear_combination hr

theorem publicBatchWrapper86_f18916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 39) = a (.wire 71 39) * a (.virt 13994) := by
  have c69873 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69874 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69875 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1133_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_9
  simp only [← c69873, ← c69874, ← c69875] at e_1133_9
  have hr := e_1133_9
  linear_combination hr

theorem publicBatchWrapper86_f18917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 43) = a (.wire 71 39) * a (.virt 13995) := by
  have c69876 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69877 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69878 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1133_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_10
  simp only [← c69876, ← c69877, ← c69878] at e_1133_10
  have hr := e_1133_10
  linear_combination hr

theorem publicBatchWrapper86_f18918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 47) = a (.wire 71 39) * a (.virt 13996) := by
  have c69879 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69880 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69881 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1133_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_11
  simp only [← c69879, ← c69880, ← c69881] at e_1133_11
  have hr := e_1133_11
  linear_combination hr

theorem publicBatchWrapper86_f18919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 51) = a (.wire 71 39) * a (.virt 13997) := by
  have c69882 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69883 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69884 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1133_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_12
  simp only [← c69882, ← c69883, ← c69884] at e_1133_12
  have hr := e_1133_12
  linear_combination hr

theorem publicBatchWrapper86_f18920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 55) = a (.wire 71 39) * a (.virt 13998) := by
  have c69885 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69886 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69887 := (publicBatchWrapper86_copies2183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1133_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_13
  simp only [← c69885, ← c69886, ← c69887] at e_1133_13
  have hr := e_1133_13
  linear_combination hr

theorem publicBatchWrapper86_f18921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 59) = a (.wire 71 39) * a (.virt 13999) := by
  have c69888 := (publicBatchWrapper86_copies2184 a h).1
  have c69889 := (publicBatchWrapper86_copies2184 a h).2.1
  have c69890 := (publicBatchWrapper86_copies2184 a h).2.2.1
  have e_1133_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_14
  simp only [← c69888, ← c69889, ← c69890] at e_1133_14
  have hr := e_1133_14
  linear_combination hr

theorem publicBatchWrapper86_f18922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 63) = a (.wire 71 39) * a (.virt 14000) := by
  have c69891 := (publicBatchWrapper86_copies2184 a h).2.2.2.1
  have c69892 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.1
  have c69893 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.1
  have e_1133_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_15
  simp only [← c69891, ← c69892, ← c69893] at e_1133_15
  have hr := e_1133_15
  linear_combination hr

theorem publicBatchWrapper86_f18923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 67) = a (.wire 71 39) * a (.virt 14001) := by
  have c69894 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.1
  have c69895 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.1
  have c69896 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.1
  have e_1133_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_16
  simp only [← c69894, ← c69895, ← c69896] at e_1133_16
  have hr := e_1133_16
  linear_combination hr

theorem publicBatchWrapper86_f18924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 71) = a (.wire 71 75) * a (.virt 14170) := by
  have c69897 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.1
  have c69898 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69899 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1133_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_17
  simp only [← c69897, ← c69898, ← c69899] at e_1133_17
  have hr := e_1133_17
  linear_combination hr

theorem publicBatchWrapper86_f18925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 75) = a (.wire 71 75) * a (.virt 14171) := by
  have c69900 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69901 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69902 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1133_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_18
  simp only [← c69900, ← c69901, ← c69902] at e_1133_18
  have hr := e_1133_18
  linear_combination hr

theorem publicBatchWrapper86_f18926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1133 79) = a (.wire 71 75) * a (.virt 14172) := by
  have c69903 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69904 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69905 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1133_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1133_19
  simp only [← c69903, ← c69904, ← c69905] at e_1133_19
  have hr := e_1133_19
  linear_combination hr

theorem publicBatchWrapper86_f18927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 3) = a (.wire 71 75) * a (.virt 14173) := by
  have c69906 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69907 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69908 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1134_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_0
  simp only [← c69906, ← c69907, ← c69908] at e_1134_0
  have hr := e_1134_0
  linear_combination hr

theorem publicBatchWrapper86_f18928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 7) = a (.wire 71 75) * a (.virt 14174) := by
  have c69909 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69910 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69911 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1134_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_1
  simp only [← c69909, ← c69910, ← c69911] at e_1134_1
  have hr := e_1134_1
  linear_combination hr

theorem publicBatchWrapper86_f18929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 11) = a (.wire 71 75) * a (.virt 14175) := by
  have c69912 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69913 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69914 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1134_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_2
  simp only [← c69912, ← c69913, ← c69914] at e_1134_2
  have hr := e_1134_2
  linear_combination hr

theorem publicBatchWrapper86_f18930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 15) = a (.wire 71 75) * a (.virt 14176) := by
  have c69915 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69916 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69917 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1134_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_3
  simp only [← c69915, ← c69916, ← c69917] at e_1134_3
  have hr := e_1134_3
  linear_combination hr

theorem publicBatchWrapper86_f18931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 19) = a (.wire 71 75) * a (.virt 14177) := by
  have c69918 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69919 := (publicBatchWrapper86_copies2184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69920 := (publicBatchWrapper86_copies2185 a h).1
  have e_1134_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_4
  simp only [← c69918, ← c69919, ← c69920] at e_1134_4
  have hr := e_1134_4
  linear_combination hr

theorem publicBatchWrapper86_f18932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 23) = a (.wire 71 75) * a (.virt 14178) := by
  have c69921 := (publicBatchWrapper86_copies2185 a h).2.1
  have c69922 := (publicBatchWrapper86_copies2185 a h).2.2.1
  have c69923 := (publicBatchWrapper86_copies2185 a h).2.2.2.1
  have e_1134_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_5
  simp only [← c69921, ← c69922, ← c69923] at e_1134_5
  have hr := e_1134_5
  linear_combination hr

theorem publicBatchWrapper86_f18933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 27) = a (.wire 71 75) * a (.virt 14179) := by
  have c69924 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.1
  have c69925 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.1
  have c69926 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.1
  have e_1134_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_6
  simp only [← c69924, ← c69925, ← c69926] at e_1134_6
  have hr := e_1134_6
  linear_combination hr

theorem publicBatchWrapper86_f18934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 31) = a (.wire 71 75) * a (.virt 14180) := by
  have c69927 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.1
  have c69928 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.1
  have c69929 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.1
  have e_1134_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_7
  simp only [← c69927, ← c69928, ← c69929] at e_1134_7
  have hr := e_1134_7
  linear_combination hr

theorem publicBatchWrapper86_f18935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 35) = a (.wire 71 75) * a (.virt 14181) := by
  have c69930 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69931 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69932 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1134_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_8
  simp only [← c69930, ← c69931, ← c69932] at e_1134_8
  have hr := e_1134_8
  linear_combination hr

theorem publicBatchWrapper86_f18936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 39) = a (.wire 71 75) * a (.virt 14182) := by
  have c69933 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69934 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69935 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1134_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_9
  simp only [← c69933, ← c69934, ← c69935] at e_1134_9
  have hr := e_1134_9
  linear_combination hr

theorem publicBatchWrapper86_f18937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 43) = a (.wire 71 75) * a (.virt 14183) := by
  have c69936 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69937 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69938 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1134_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_10
  simp only [← c69936, ← c69937, ← c69938] at e_1134_10
  have hr := e_1134_10
  linear_combination hr

theorem publicBatchWrapper86_f18938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 47) = a (.wire 71 75) * a (.virt 14184) := by
  have c69939 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69940 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69941 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1134_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_11
  simp only [← c69939, ← c69940, ← c69941] at e_1134_11
  have hr := e_1134_11
  linear_combination hr

theorem publicBatchWrapper86_f18939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 51) = a (.wire 71 75) * a (.virt 14185) := by
  have c69942 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69943 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69944 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1134_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_12
  simp only [← c69942, ← c69943, ← c69944] at e_1134_12
  have hr := e_1134_12
  linear_combination hr

theorem publicBatchWrapper86_f18940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 55) = a (.wire 71 75) * a (.virt 14186) := by
  have c69945 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69946 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69947 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1134_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_13
  simp only [← c69945, ← c69946, ← c69947] at e_1134_13
  have hr := e_1134_13
  linear_combination hr

theorem publicBatchWrapper86_f18941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 59) = a (.wire 71 75) * a (.virt 14187) := by
  have c69948 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69949 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69950 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1134_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_14
  simp only [← c69948, ← c69949, ← c69950] at e_1134_14
  have hr := e_1134_14
  linear_combination hr

theorem publicBatchWrapper86_f18942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 63) = a (.wire 71 75) * a (.virt 14188) := by
  have c69951 := (publicBatchWrapper86_copies2185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69952 := (publicBatchWrapper86_copies2186 a h).1
  have c69953 := (publicBatchWrapper86_copies2186 a h).2.1
  have e_1134_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_15
  simp only [← c69951, ← c69952, ← c69953] at e_1134_15
  have hr := e_1134_15
  linear_combination hr

theorem publicBatchWrapper86_f18943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 67) = a (.wire 71 75) * a (.virt 14189) := by
  have c69954 := (publicBatchWrapper86_copies2186 a h).2.2.1
  have c69955 := (publicBatchWrapper86_copies2186 a h).2.2.2.1
  have c69956 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.1
  have e_1134_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_16
  simp only [← c69954, ← c69955, ← c69956] at e_1134_16
  have hr := e_1134_16
  linear_combination hr

theorem publicBatchWrapper86_f18944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 71) = a (.wire 71 75) * a (.virt 14190) := by
  have c69957 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.1
  have c69958 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.1
  have c69959 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.1
  have e_1134_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_17
  simp only [← c69957, ← c69958, ← c69959] at e_1134_17
  have hr := e_1134_17
  linear_combination hr

theorem publicBatchWrapper86_f18945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 75) = a (.wire 71 75) * a (.virt 14191) := by
  have c69960 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.1
  have c69961 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.1
  have c69962 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1134_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_18
  simp only [← c69960, ← c69961, ← c69962] at e_1134_18
  have hr := e_1134_18
  linear_combination hr

theorem publicBatchWrapper86_f18946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1134 79) = a (.wire 71 75) * a (.virt 14192) := by
  have c69963 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69964 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69965 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1134_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1134_19
  simp only [← c69963, ← c69964, ← c69965] at e_1134_19
  have hr := e_1134_19
  linear_combination hr

theorem publicBatchWrapper86_f18947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 3) = a (.wire 71 75) * a (.virt 14193) := by
  have c69966 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69967 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69968 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1135_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_0
  simp only [← c69966, ← c69967, ← c69968] at e_1135_0
  have hr := e_1135_0
  linear_combination hr

theorem publicBatchWrapper86_f18948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 7) = a (.wire 71 75) * a (.virt 14194) := by
  have c69969 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69970 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69971 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1135_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_1
  simp only [← c69969, ← c69970, ← c69971] at e_1135_1
  have hr := e_1135_1
  linear_combination hr

theorem publicBatchWrapper86_f18949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 11) = a (.wire 71 75) * a (.virt 14195) := by
  have c69972 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69973 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69974 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1135_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_2
  simp only [← c69972, ← c69973, ← c69974] at e_1135_2
  have hr := e_1135_2
  linear_combination hr

theorem publicBatchWrapper86_f18950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 15) = a (.wire 71 75) * a (.virt 14196) := by
  have c69975 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69976 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69977 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1135_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_3
  simp only [← c69975, ← c69976, ← c69977] at e_1135_3
  have hr := e_1135_3
  linear_combination hr

theorem publicBatchWrapper86_f18951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 19) = a (.wire 71 75) * a (.virt 14197) := by
  have c69978 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69979 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69980 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1135_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_4
  simp only [← c69978, ← c69979, ← c69980] at e_1135_4
  have hr := e_1135_4
  linear_combination hr

theorem publicBatchWrapper86_f18952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 23) = a (.wire 71 75) * a (.virt 14198) := by
  have c69981 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69982 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69983 := (publicBatchWrapper86_copies2186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1135_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_5
  simp only [← c69981, ← c69982, ← c69983] at e_1135_5
  have hr := e_1135_5
  linear_combination hr

theorem publicBatchWrapper86_f18953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 27) = a (.wire 71 75) * a (.virt 14199) := by
  have c69984 := (publicBatchWrapper86_copies2187 a h).1
  have c69985 := (publicBatchWrapper86_copies2187 a h).2.1
  have c69986 := (publicBatchWrapper86_copies2187 a h).2.2.1
  have e_1135_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_6
  simp only [← c69984, ← c69985, ← c69986] at e_1135_6
  have hr := e_1135_6
  linear_combination hr

theorem publicBatchWrapper86_f18954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 31) = a (.wire 71 75) * a (.virt 14200) := by
  have c69987 := (publicBatchWrapper86_copies2187 a h).2.2.2.1
  have c69988 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.1
  have c69989 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.1
  have e_1135_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_7
  simp only [← c69987, ← c69988, ← c69989] at e_1135_7
  have hr := e_1135_7
  linear_combination hr

theorem publicBatchWrapper86_f18955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 35) = a (.wire 71 75) * a (.virt 14201) := by
  have c69990 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.1
  have c69991 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.1
  have c69992 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.1
  have e_1135_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_8
  simp only [← c69990, ← c69991, ← c69992] at e_1135_8
  have hr := e_1135_8
  linear_combination hr

theorem publicBatchWrapper86_f18956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 39) = a (.wire 73 31) * a (.virt 14370) := by
  have c69993 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.1
  have c69994 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69995 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1135_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_9
  simp only [← c69993, ← c69994, ← c69995] at e_1135_9
  have hr := e_1135_9
  linear_combination hr

theorem publicBatchWrapper86_f18957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 43) = a (.wire 73 31) * a (.virt 14371) := by
  have c69996 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69997 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69998 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1135_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_10
  simp only [← c69996, ← c69997, ← c69998] at e_1135_10
  have hr := e_1135_10
  linear_combination hr

theorem publicBatchWrapper86_f18958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 47) = a (.wire 73 31) * a (.virt 14372) := by
  have c69999 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70000 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70001 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1135_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_11
  simp only [← c69999, ← c70000, ← c70001] at e_1135_11
  have hr := e_1135_11
  linear_combination hr

theorem publicBatchWrapper86_f18959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 51) = a (.wire 73 31) * a (.virt 14373) := by
  have c70002 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70003 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70004 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1135_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_12
  simp only [← c70002, ← c70003, ← c70004] at e_1135_12
  have hr := e_1135_12
  linear_combination hr

theorem publicBatchWrapper86_f18960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 55) = a (.wire 73 31) * a (.virt 14374) := by
  have c70005 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70006 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70007 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1135_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_13
  simp only [← c70005, ← c70006, ← c70007] at e_1135_13
  have hr := e_1135_13
  linear_combination hr

theorem publicBatchWrapper86_f18961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 59) = a (.wire 73 31) * a (.virt 14375) := by
  have c70008 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70009 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70010 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1135_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_14
  simp only [← c70008, ← c70009, ← c70010] at e_1135_14
  have hr := e_1135_14
  linear_combination hr

theorem publicBatchWrapper86_f18962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 63) = a (.wire 73 31) * a (.virt 14376) := by
  have c70011 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70012 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70013 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1135_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_15
  simp only [← c70011, ← c70012, ← c70013] at e_1135_15
  have hr := e_1135_15
  linear_combination hr

theorem publicBatchWrapper86_f18963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 67) = a (.wire 73 31) * a (.virt 14377) := by
  have c70014 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70015 := (publicBatchWrapper86_copies2187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70016 := (publicBatchWrapper86_copies2188 a h).1
  have e_1135_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_16
  simp only [← c70014, ← c70015, ← c70016] at e_1135_16
  have hr := e_1135_16
  linear_combination hr

theorem publicBatchWrapper86_f18964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 71) = a (.wire 73 31) * a (.virt 14378) := by
  have c70017 := (publicBatchWrapper86_copies2188 a h).2.1
  have c70018 := (publicBatchWrapper86_copies2188 a h).2.2.1
  have c70019 := (publicBatchWrapper86_copies2188 a h).2.2.2.1
  have e_1135_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_17
  simp only [← c70017, ← c70018, ← c70019] at e_1135_17
  have hr := e_1135_17
  linear_combination hr

theorem publicBatchWrapper86_f18965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 75) = a (.wire 73 31) * a (.virt 14379) := by
  have c70020 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.1
  have c70021 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.1
  have c70022 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.1
  have e_1135_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_18
  simp only [← c70020, ← c70021, ← c70022] at e_1135_18
  have hr := e_1135_18
  linear_combination hr

theorem publicBatchWrapper86_f18966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1135 79) = a (.wire 73 31) * a (.virt 14380) := by
  have c70023 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.1
  have c70024 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.1
  have c70025 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.1
  have e_1135_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1135_19
  simp only [← c70023, ← c70024, ← c70025] at e_1135_19
  have hr := e_1135_19
  linear_combination hr

theorem publicBatchWrapper86_f18967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 3) = a (.wire 73 31) * a (.virt 14381) := by
  have c70026 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70027 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70028 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1136_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_0
  simp only [← c70026, ← c70027, ← c70028] at e_1136_0
  have hr := e_1136_0
  linear_combination hr

theorem publicBatchWrapper86_f18968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 7) = a (.wire 73 31) * a (.virt 14382) := by
  have c70029 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70030 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70031 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1136_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_1
  simp only [← c70029, ← c70030, ← c70031] at e_1136_1
  have hr := e_1136_1
  linear_combination hr

theorem publicBatchWrapper86_f18969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 11) = a (.wire 73 31) * a (.virt 14383) := by
  have c70032 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70033 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70034 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1136_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_2
  simp only [← c70032, ← c70033, ← c70034] at e_1136_2
  have hr := e_1136_2
  linear_combination hr

theorem publicBatchWrapper86_f18970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 15) = a (.wire 73 31) * a (.virt 14384) := by
  have c70035 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70036 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70037 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1136_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_3
  simp only [← c70035, ← c70036, ← c70037] at e_1136_3
  have hr := e_1136_3
  linear_combination hr

theorem publicBatchWrapper86_f18971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 19) = a (.wire 73 31) * a (.virt 14385) := by
  have c70038 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70039 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70040 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1136_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_4
  simp only [← c70038, ← c70039, ← c70040] at e_1136_4
  have hr := e_1136_4
  linear_combination hr

theorem publicBatchWrapper86_f18972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 23) = a (.wire 73 31) * a (.virt 14386) := by
  have c70041 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70042 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70043 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1136_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_5
  simp only [← c70041, ← c70042, ← c70043] at e_1136_5
  have hr := e_1136_5
  linear_combination hr

theorem publicBatchWrapper86_f18973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 27) = a (.wire 73 31) * a (.virt 14387) := by
  have c70044 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70045 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70046 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1136_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_6
  simp only [← c70044, ← c70045, ← c70046] at e_1136_6
  have hr := e_1136_6
  linear_combination hr

theorem publicBatchWrapper86_f18974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 31) = a (.wire 73 31) * a (.virt 14388) := by
  have c70047 := (publicBatchWrapper86_copies2188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70048 := (publicBatchWrapper86_copies2189 a h).1
  have c70049 := (publicBatchWrapper86_copies2189 a h).2.1
  have e_1136_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_7
  simp only [← c70047, ← c70048, ← c70049] at e_1136_7
  have hr := e_1136_7
  linear_combination hr

theorem publicBatchWrapper86_f18975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 35) = a (.wire 73 31) * a (.virt 14389) := by
  have c70050 := (publicBatchWrapper86_copies2189 a h).2.2.1
  have c70051 := (publicBatchWrapper86_copies2189 a h).2.2.2.1
  have c70052 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.1
  have e_1136_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_8
  simp only [← c70050, ← c70051, ← c70052] at e_1136_8
  have hr := e_1136_8
  linear_combination hr

theorem publicBatchWrapper86_f18976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 39) = a (.wire 73 31) * a (.virt 14390) := by
  have c70053 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.1
  have c70054 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.1
  have c70055 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.1
  have e_1136_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_9
  simp only [← c70053, ← c70054, ← c70055] at e_1136_9
  have hr := e_1136_9
  linear_combination hr

theorem publicBatchWrapper86_f18977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 43) = a (.wire 73 31) * a (.virt 14391) := by
  have c70056 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.1
  have c70057 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.1
  have c70058 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1136_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_10
  simp only [← c70056, ← c70057, ← c70058] at e_1136_10
  have hr := e_1136_10
  linear_combination hr

theorem publicBatchWrapper86_f18978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 47) = a (.wire 73 31) * a (.virt 14392) := by
  have c70059 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70060 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70061 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1136_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_11
  simp only [← c70059, ← c70060, ← c70061] at e_1136_11
  have hr := e_1136_11
  linear_combination hr

theorem publicBatchWrapper86_f18979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 51) = a (.wire 73 31) * a (.virt 14393) := by
  have c70062 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70063 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70064 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1136_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_12
  simp only [← c70062, ← c70063, ← c70064] at e_1136_12
  have hr := e_1136_12
  linear_combination hr

theorem publicBatchWrapper86_f18980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 55) = a (.wire 73 31) * a (.virt 14394) := by
  have c70065 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70066 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70067 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1136_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_13
  simp only [← c70065, ← c70066, ← c70067] at e_1136_13
  have hr := e_1136_13
  linear_combination hr

theorem publicBatchWrapper86_f18981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 59) = a (.wire 73 31) * a (.virt 14395) := by
  have c70068 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70069 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70070 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1136_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_14
  simp only [← c70068, ← c70069, ← c70070] at e_1136_14
  have hr := e_1136_14
  linear_combination hr

theorem publicBatchWrapper86_f18982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 63) = a (.wire 73 31) * a (.virt 14396) := by
  have c70071 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70072 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70073 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1136_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_15
  simp only [← c70071, ← c70072, ← c70073] at e_1136_15
  have hr := e_1136_15
  linear_combination hr

theorem publicBatchWrapper86_f18983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 67) = a (.wire 73 31) * a (.virt 14397) := by
  have c70074 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70075 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70076 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1136_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_16
  simp only [← c70074, ← c70075, ← c70076] at e_1136_16
  have hr := e_1136_16
  linear_combination hr

theorem publicBatchWrapper86_f18984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 71) = a (.wire 73 31) * a (.virt 14398) := by
  have c70077 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70078 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70079 := (publicBatchWrapper86_copies2189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1136_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_17
  simp only [← c70077, ← c70078, ← c70079] at e_1136_17
  have hr := e_1136_17
  linear_combination hr

theorem publicBatchWrapper86_f18985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 75) = a (.wire 73 31) * a (.virt 14399) := by
  have c70080 := (publicBatchWrapper86_copies2190 a h).1
  have c70081 := (publicBatchWrapper86_copies2190 a h).2.1
  have c70082 := (publicBatchWrapper86_copies2190 a h).2.2.1
  have e_1136_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_18
  simp only [← c70080, ← c70081, ← c70082] at e_1136_18
  have hr := e_1136_18
  linear_combination hr

theorem publicBatchWrapper86_f18986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1136 79) = a (.wire 73 31) * a (.virt 14400) := by
  have c70083 := (publicBatchWrapper86_copies2190 a h).2.2.2.1
  have c70084 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.1
  have c70085 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.1
  have e_1136_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1136_19
  simp only [← c70083, ← c70084, ← c70085] at e_1136_19
  have hr := e_1136_19
  linear_combination hr

theorem publicBatchWrapper86_f18987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 3) = a (.wire 73 31) * a (.virt 14401) := by
  have c70086 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.1
  have c70087 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.1
  have c70088 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.1
  have e_1137_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_0
  simp only [← c70086, ← c70087, ← c70088] at e_1137_0
  have hr := e_1137_0
  linear_combination hr

theorem publicBatchWrapper86_f18988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 7) = a (.wire 73 67) * a (.virt 14570) := by
  have c70089 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.1
  have c70090 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70091 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1137_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_1
  simp only [← c70089, ← c70090, ← c70091] at e_1137_1
  have hr := e_1137_1
  linear_combination hr

theorem publicBatchWrapper86_f18989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 11) = a (.wire 73 67) * a (.virt 14571) := by
  have c70092 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70093 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70094 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1137_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_2
  simp only [← c70092, ← c70093, ← c70094] at e_1137_2
  have hr := e_1137_2
  linear_combination hr

theorem publicBatchWrapper86_f18990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 15) = a (.wire 73 67) * a (.virt 14572) := by
  have c70095 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70096 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70097 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1137_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_3
  simp only [← c70095, ← c70096, ← c70097] at e_1137_3
  have hr := e_1137_3
  linear_combination hr

theorem publicBatchWrapper86_f18991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 19) = a (.wire 73 67) * a (.virt 14573) := by
  have c70098 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70099 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70100 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1137_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_4
  simp only [← c70098, ← c70099, ← c70100] at e_1137_4
  have hr := e_1137_4
  linear_combination hr

theorem publicBatchWrapper86_f18992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 23) = a (.wire 73 67) * a (.virt 14574) := by
  have c70101 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70102 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70103 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1137_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_5
  simp only [← c70101, ← c70102, ← c70103] at e_1137_5
  have hr := e_1137_5
  linear_combination hr

theorem publicBatchWrapper86_f18993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 27) = a (.wire 73 67) * a (.virt 14575) := by
  have c70104 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70105 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70106 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1137_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_6
  simp only [← c70104, ← c70105, ← c70106] at e_1137_6
  have hr := e_1137_6
  linear_combination hr

theorem publicBatchWrapper86_f18994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 31) = a (.wire 73 67) * a (.virt 14576) := by
  have c70107 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70108 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70109 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1137_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_7
  simp only [← c70107, ← c70108, ← c70109] at e_1137_7
  have hr := e_1137_7
  linear_combination hr

theorem publicBatchWrapper86_f18995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 35) = a (.wire 73 67) * a (.virt 14577) := by
  have c70110 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70111 := (publicBatchWrapper86_copies2190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70112 := (publicBatchWrapper86_copies2191 a h).1
  have e_1137_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_8
  simp only [← c70110, ← c70111, ← c70112] at e_1137_8
  have hr := e_1137_8
  linear_combination hr

theorem publicBatchWrapper86_f18996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 39) = a (.wire 73 67) * a (.virt 14578) := by
  have c70113 := (publicBatchWrapper86_copies2191 a h).2.1
  have c70114 := (publicBatchWrapper86_copies2191 a h).2.2.1
  have c70115 := (publicBatchWrapper86_copies2191 a h).2.2.2.1
  have e_1137_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_9
  simp only [← c70113, ← c70114, ← c70115] at e_1137_9
  have hr := e_1137_9
  linear_combination hr

theorem publicBatchWrapper86_f18997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 43) = a (.wire 73 67) * a (.virt 14579) := by
  have c70116 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.1
  have c70117 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.1
  have c70118 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.1
  have e_1137_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_10
  simp only [← c70116, ← c70117, ← c70118] at e_1137_10
  have hr := e_1137_10
  linear_combination hr

theorem publicBatchWrapper86_f18998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 47) = a (.wire 73 67) * a (.virt 14580) := by
  have c70119 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.1
  have c70120 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.1
  have c70121 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.1
  have e_1137_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_11
  simp only [← c70119, ← c70120, ← c70121] at e_1137_11
  have hr := e_1137_11
  linear_combination hr

theorem publicBatchWrapper86_f18999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 51) = a (.wire 73 67) * a (.virt 14581) := by
  have c70122 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70123 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70124 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1137_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_12
  simp only [← c70122, ← c70123, ← c70124] at e_1137_12
  have hr := e_1137_12
  linear_combination hr

theorem publicBatchWrapper86_f19000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 55) = a (.wire 73 67) * a (.virt 14582) := by
  have c70125 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70126 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70127 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1137_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_13
  simp only [← c70125, ← c70126, ← c70127] at e_1137_13
  have hr := e_1137_13
  linear_combination hr

theorem publicBatchWrapper86_f19001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 59) = a (.wire 73 67) * a (.virt 14583) := by
  have c70128 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70129 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70130 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1137_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_14
  simp only [← c70128, ← c70129, ← c70130] at e_1137_14
  have hr := e_1137_14
  linear_combination hr

theorem publicBatchWrapper86_f19002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 63) = a (.wire 73 67) * a (.virt 14584) := by
  have c70131 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70132 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70133 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1137_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_15
  simp only [← c70131, ← c70132, ← c70133] at e_1137_15
  have hr := e_1137_15
  linear_combination hr

theorem publicBatchWrapper86_f19003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 67) = a (.wire 73 67) * a (.virt 14585) := by
  have c70134 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70135 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70136 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1137_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_16
  simp only [← c70134, ← c70135, ← c70136] at e_1137_16
  have hr := e_1137_16
  linear_combination hr

theorem publicBatchWrapper86_f19004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 71) = a (.wire 73 67) * a (.virt 14586) := by
  have c70137 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70138 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70139 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1137_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_17
  simp only [← c70137, ← c70138, ← c70139] at e_1137_17
  have hr := e_1137_17
  linear_combination hr

theorem publicBatchWrapper86_f19005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 75) = a (.wire 73 67) * a (.virt 14587) := by
  have c70140 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70141 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70142 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1137_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_18
  simp only [← c70140, ← c70141, ← c70142] at e_1137_18
  have hr := e_1137_18
  linear_combination hr

theorem publicBatchWrapper86_f19006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1137 79) = a (.wire 73 67) * a (.virt 14588) := by
  have c70143 := (publicBatchWrapper86_copies2191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70144 := (publicBatchWrapper86_copies2192 a h).1
  have c70145 := (publicBatchWrapper86_copies2192 a h).2.1
  have e_1137_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1137_19
  simp only [← c70143, ← c70144, ← c70145] at e_1137_19
  have hr := e_1137_19
  linear_combination hr

theorem publicBatchWrapper86_f19007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 3) = a (.wire 73 67) * a (.virt 14589) := by
  have c70146 := (publicBatchWrapper86_copies2192 a h).2.2.1
  have c70147 := (publicBatchWrapper86_copies2192 a h).2.2.2.1
  have c70148 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.1
  have e_1138_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_0
  simp only [← c70146, ← c70147, ← c70148] at e_1138_0
  have hr := e_1138_0
  linear_combination hr

theorem publicBatchWrapper86_f19008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 7) = a (.wire 73 67) * a (.virt 14590) := by
  have c70149 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.1
  have c70150 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.1
  have c70151 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.1
  have e_1138_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_1
  simp only [← c70149, ← c70150, ← c70151] at e_1138_1
  have hr := e_1138_1
  linear_combination hr

theorem publicBatchWrapper86_f19009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 11) = a (.wire 73 67) * a (.virt 14591) := by
  have c70152 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.1
  have c70153 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.1
  have c70154 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1138_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_2
  simp only [← c70152, ← c70153, ← c70154] at e_1138_2
  have hr := e_1138_2
  linear_combination hr

theorem publicBatchWrapper86_f19010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 15) = a (.wire 73 67) * a (.virt 14592) := by
  have c70155 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70156 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70157 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1138_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_3
  simp only [← c70155, ← c70156, ← c70157] at e_1138_3
  have hr := e_1138_3
  linear_combination hr

theorem publicBatchWrapper86_f19011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 19) = a (.wire 73 67) * a (.virt 14593) := by
  have c70158 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70159 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70160 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1138_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_4
  simp only [← c70158, ← c70159, ← c70160] at e_1138_4
  have hr := e_1138_4
  linear_combination hr

theorem publicBatchWrapper86_f19012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 23) = a (.wire 73 67) * a (.virt 14594) := by
  have c70161 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70162 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70163 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1138_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_5
  simp only [← c70161, ← c70162, ← c70163] at e_1138_5
  have hr := e_1138_5
  linear_combination hr

theorem publicBatchWrapper86_f19013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 27) = a (.wire 73 67) * a (.virt 14595) := by
  have c70164 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70165 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70166 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1138_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_6
  simp only [← c70164, ← c70165, ← c70166] at e_1138_6
  have hr := e_1138_6
  linear_combination hr

theorem publicBatchWrapper86_f19014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 31) = a (.wire 73 67) * a (.virt 14596) := by
  have c70167 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70168 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70169 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1138_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_7
  simp only [← c70167, ← c70168, ← c70169] at e_1138_7
  have hr := e_1138_7
  linear_combination hr

theorem publicBatchWrapper86_f19015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 35) = a (.wire 73 67) * a (.virt 14597) := by
  have c70170 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70171 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70172 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1138_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_8
  simp only [← c70170, ← c70171, ← c70172] at e_1138_8
  have hr := e_1138_8
  linear_combination hr

theorem publicBatchWrapper86_f19016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 39) = a (.wire 73 67) * a (.virt 14598) := by
  have c70173 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70174 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70175 := (publicBatchWrapper86_copies2192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1138_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_9
  simp only [← c70173, ← c70174, ← c70175] at e_1138_9
  have hr := e_1138_9
  linear_combination hr

theorem publicBatchWrapper86_f19017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 43) = a (.wire 73 67) * a (.virt 14599) := by
  have c70176 := (publicBatchWrapper86_copies2193 a h).1
  have c70177 := (publicBatchWrapper86_copies2193 a h).2.1
  have c70178 := (publicBatchWrapper86_copies2193 a h).2.2.1
  have e_1138_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_10
  simp only [← c70176, ← c70177, ← c70178] at e_1138_10
  have hr := e_1138_10
  linear_combination hr

theorem publicBatchWrapper86_f19018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 47) = a (.wire 73 67) * a (.virt 14600) := by
  have c70179 := (publicBatchWrapper86_copies2193 a h).2.2.2.1
  have c70180 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.1
  have c70181 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.1
  have e_1138_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_11
  simp only [← c70179, ← c70180, ← c70181] at e_1138_11
  have hr := e_1138_11
  linear_combination hr

theorem publicBatchWrapper86_f19019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 51) = a (.wire 73 67) * a (.virt 14601) := by
  have c70182 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.1
  have c70183 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.1
  have c70184 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.1
  have e_1138_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_12
  simp only [← c70182, ← c70183, ← c70184] at e_1138_12
  have hr := e_1138_12
  linear_combination hr

theorem publicBatchWrapper86_f19020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 55) = a (.wire 76 23) * a (.virt 14770) := by
  have c70185 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.1
  have c70186 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70187 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1138_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_13
  simp only [← c70185, ← c70186, ← c70187] at e_1138_13
  have hr := e_1138_13
  linear_combination hr

theorem publicBatchWrapper86_f19021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 59) = a (.wire 76 23) * a (.virt 14771) := by
  have c70188 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70189 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70190 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1138_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_14
  simp only [← c70188, ← c70189, ← c70190] at e_1138_14
  have hr := e_1138_14
  linear_combination hr

theorem publicBatchWrapper86_f19022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 63) = a (.wire 76 23) * a (.virt 14772) := by
  have c70191 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70192 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70193 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1138_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_15
  simp only [← c70191, ← c70192, ← c70193] at e_1138_15
  have hr := e_1138_15
  linear_combination hr

theorem publicBatchWrapper86_f19023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 67) = a (.wire 76 23) * a (.virt 14773) := by
  have c70194 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70195 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70196 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1138_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_16
  simp only [← c70194, ← c70195, ← c70196] at e_1138_16
  have hr := e_1138_16
  linear_combination hr

theorem publicBatchWrapper86_f19024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 71) = a (.wire 76 23) * a (.virt 14774) := by
  have c70197 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70198 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70199 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1138_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_17
  simp only [← c70197, ← c70198, ← c70199] at e_1138_17
  have hr := e_1138_17
  linear_combination hr

theorem publicBatchWrapper86_f19025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 75) = a (.wire 76 23) * a (.virt 14775) := by
  have c70200 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70201 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70202 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1138_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_18
  simp only [← c70200, ← c70201, ← c70202] at e_1138_18
  have hr := e_1138_18
  linear_combination hr

theorem publicBatchWrapper86_f19026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1138 79) = a (.wire 76 23) * a (.virt 14776) := by
  have c70203 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70204 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70205 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1138_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1138_19
  simp only [← c70203, ← c70204, ← c70205] at e_1138_19
  have hr := e_1138_19
  linear_combination hr

theorem publicBatchWrapper86_f19027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 3) = a (.wire 76 23) * a (.virt 14777) := by
  have c70206 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70207 := (publicBatchWrapper86_copies2193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70208 := (publicBatchWrapper86_copies2194 a h).1
  have e_1139_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_0
  simp only [← c70206, ← c70207, ← c70208] at e_1139_0
  have hr := e_1139_0
  linear_combination hr

theorem publicBatchWrapper86_f19028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 7) = a (.wire 76 23) * a (.virt 14778) := by
  have c70209 := (publicBatchWrapper86_copies2194 a h).2.1
  have c70210 := (publicBatchWrapper86_copies2194 a h).2.2.1
  have c70211 := (publicBatchWrapper86_copies2194 a h).2.2.2.1
  have e_1139_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_1
  simp only [← c70209, ← c70210, ← c70211] at e_1139_1
  have hr := e_1139_1
  linear_combination hr

theorem publicBatchWrapper86_f19029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 11) = a (.wire 76 23) * a (.virt 14779) := by
  have c70212 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.1
  have c70213 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.1
  have c70214 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.1
  have e_1139_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_2
  simp only [← c70212, ← c70213, ← c70214] at e_1139_2
  have hr := e_1139_2
  linear_combination hr

theorem publicBatchWrapper86_f19030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 15) = a (.wire 76 23) * a (.virt 14780) := by
  have c70215 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.1
  have c70216 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.1
  have c70217 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.1
  have e_1139_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_3
  simp only [← c70215, ← c70216, ← c70217] at e_1139_3
  have hr := e_1139_3
  linear_combination hr

theorem publicBatchWrapper86_f19031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 19) = a (.wire 76 23) * a (.virt 14781) := by
  have c70218 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70219 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70220 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1139_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_4
  simp only [← c70218, ← c70219, ← c70220] at e_1139_4
  have hr := e_1139_4
  linear_combination hr

theorem publicBatchWrapper86_f19032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 23) = a (.wire 76 23) * a (.virt 14782) := by
  have c70221 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70222 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70223 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1139_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_5
  simp only [← c70221, ← c70222, ← c70223] at e_1139_5
  have hr := e_1139_5
  linear_combination hr

theorem publicBatchWrapper86_f19033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 27) = a (.wire 76 23) * a (.virt 14783) := by
  have c70224 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70225 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70226 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1139_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_6
  simp only [← c70224, ← c70225, ← c70226] at e_1139_6
  have hr := e_1139_6
  linear_combination hr

theorem publicBatchWrapper86_f19034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 31) = a (.wire 76 23) * a (.virt 14784) := by
  have c70227 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70228 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70229 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1139_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_7
  simp only [← c70227, ← c70228, ← c70229] at e_1139_7
  have hr := e_1139_7
  linear_combination hr

theorem publicBatchWrapper86_f19035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 35) = a (.wire 76 23) * a (.virt 14785) := by
  have c70230 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70231 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70232 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1139_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_8
  simp only [← c70230, ← c70231, ← c70232] at e_1139_8
  have hr := e_1139_8
  linear_combination hr

theorem publicBatchWrapper86_f19036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 39) = a (.wire 76 23) * a (.virt 14786) := by
  have c70233 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70234 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70235 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1139_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_9
  simp only [← c70233, ← c70234, ← c70235] at e_1139_9
  have hr := e_1139_9
  linear_combination hr

theorem publicBatchWrapper86_f19037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 43) = a (.wire 76 23) * a (.virt 14787) := by
  have c70236 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70237 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70238 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1139_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_10
  simp only [← c70236, ← c70237, ← c70238] at e_1139_10
  have hr := e_1139_10
  linear_combination hr

theorem publicBatchWrapper86_f19038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 47) = a (.wire 76 23) * a (.virt 14788) := by
  have c70239 := (publicBatchWrapper86_copies2194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70240 := (publicBatchWrapper86_copies2195 a h).1
  have c70241 := (publicBatchWrapper86_copies2195 a h).2.1
  have e_1139_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_11
  simp only [← c70239, ← c70240, ← c70241] at e_1139_11
  have hr := e_1139_11
  linear_combination hr

theorem publicBatchWrapper86_f19039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 51) = a (.wire 76 23) * a (.virt 14789) := by
  have c70242 := (publicBatchWrapper86_copies2195 a h).2.2.1
  have c70243 := (publicBatchWrapper86_copies2195 a h).2.2.2.1
  have c70244 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.1
  have e_1139_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_12
  simp only [← c70242, ← c70243, ← c70244] at e_1139_12
  have hr := e_1139_12
  linear_combination hr

theorem publicBatchWrapper86_f19040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 55) = a (.wire 76 23) * a (.virt 14790) := by
  have c70245 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.1
  have c70246 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.1
  have c70247 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.1
  have e_1139_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_13
  simp only [← c70245, ← c70246, ← c70247] at e_1139_13
  have hr := e_1139_13
  linear_combination hr

theorem publicBatchWrapper86_f19041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 59) = a (.wire 76 23) * a (.virt 14791) := by
  have c70248 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.1
  have c70249 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.1
  have c70250 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1139_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_14
  simp only [← c70248, ← c70249, ← c70250] at e_1139_14
  have hr := e_1139_14
  linear_combination hr

theorem publicBatchWrapper86_f19042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 63) = a (.wire 76 23) * a (.virt 14792) := by
  have c70251 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70252 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70253 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1139_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_15
  simp only [← c70251, ← c70252, ← c70253] at e_1139_15
  have hr := e_1139_15
  linear_combination hr

theorem publicBatchWrapper86_f19043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 67) = a (.wire 76 23) * a (.virt 14793) := by
  have c70254 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70255 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70256 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1139_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_16
  simp only [← c70254, ← c70255, ← c70256] at e_1139_16
  have hr := e_1139_16
  linear_combination hr

theorem publicBatchWrapper86_f19044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 71) = a (.wire 76 23) * a (.virt 14794) := by
  have c70257 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70258 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70259 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1139_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_17
  simp only [← c70257, ← c70258, ← c70259] at e_1139_17
  have hr := e_1139_17
  linear_combination hr

theorem publicBatchWrapper86_f19045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 75) = a (.wire 76 23) * a (.virt 14795) := by
  have c70260 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70261 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70262 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1139_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_18
  simp only [← c70260, ← c70261, ← c70262] at e_1139_18
  have hr := e_1139_18
  linear_combination hr

theorem publicBatchWrapper86_f19046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1139 79) = a (.wire 76 23) * a (.virt 14796) := by
  have c70263 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70264 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70265 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1139_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1139_19
  simp only [← c70263, ← c70264, ← c70265] at e_1139_19
  have hr := e_1139_19
  linear_combination hr

theorem publicBatchWrapper86_f19047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 3) = a (.wire 76 23) * a (.virt 14797) := by
  have c70266 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70267 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70268 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1140_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_0
  simp only [← c70266, ← c70267, ← c70268] at e_1140_0
  have hr := e_1140_0
  linear_combination hr

theorem publicBatchWrapper86_f19048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 7) = a (.wire 76 23) * a (.virt 14798) := by
  have c70269 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70270 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70271 := (publicBatchWrapper86_copies2195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1140_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_1
  simp only [← c70269, ← c70270, ← c70271] at e_1140_1
  have hr := e_1140_1
  linear_combination hr

theorem publicBatchWrapper86_f19049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 11) = a (.wire 76 23) * a (.virt 14799) := by
  have c70272 := (publicBatchWrapper86_copies2196 a h).1
  have c70273 := (publicBatchWrapper86_copies2196 a h).2.1
  have c70274 := (publicBatchWrapper86_copies2196 a h).2.2.1
  have e_1140_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_2
  simp only [← c70272, ← c70273, ← c70274] at e_1140_2
  have hr := e_1140_2
  linear_combination hr

theorem publicBatchWrapper86_f19050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 15) = a (.wire 76 23) * a (.virt 14800) := by
  have c70275 := (publicBatchWrapper86_copies2196 a h).2.2.2.1
  have c70276 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.1
  have c70277 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.1
  have e_1140_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_3
  simp only [← c70275, ← c70276, ← c70277] at e_1140_3
  have hr := e_1140_3
  linear_combination hr

theorem publicBatchWrapper86_f19051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 19) = a (.wire 76 23) * a (.virt 14801) := by
  have c70278 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.1
  have c70279 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.1
  have c70280 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.1
  have e_1140_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_4
  simp only [← c70278, ← c70279, ← c70280] at e_1140_4
  have hr := e_1140_4
  linear_combination hr

theorem publicBatchWrapper86_f19052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 23) = a (.wire 76 59) * a (.virt 14970) := by
  have c70281 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.1
  have c70282 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70283 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1140_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_5
  simp only [← c70281, ← c70282, ← c70283] at e_1140_5
  have hr := e_1140_5
  linear_combination hr

theorem publicBatchWrapper86_f19053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 27) = a (.wire 76 59) * a (.virt 14971) := by
  have c70284 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70285 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70286 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1140_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_6
  simp only [← c70284, ← c70285, ← c70286] at e_1140_6
  have hr := e_1140_6
  linear_combination hr

theorem publicBatchWrapper86_f19054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 31) = a (.wire 76 59) * a (.virt 14972) := by
  have c70287 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70288 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70289 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1140_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_7
  simp only [← c70287, ← c70288, ← c70289] at e_1140_7
  have hr := e_1140_7
  linear_combination hr

theorem publicBatchWrapper86_f19055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 35) = a (.wire 76 59) * a (.virt 14973) := by
  have c70290 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70291 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70292 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1140_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_8
  simp only [← c70290, ← c70291, ← c70292] at e_1140_8
  have hr := e_1140_8
  linear_combination hr

theorem publicBatchWrapper86_f19056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 39) = a (.wire 76 59) * a (.virt 14974) := by
  have c70293 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70294 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70295 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1140_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_9
  simp only [← c70293, ← c70294, ← c70295] at e_1140_9
  have hr := e_1140_9
  linear_combination hr

theorem publicBatchWrapper86_f19057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 43) = a (.wire 76 59) * a (.virt 14975) := by
  have c70296 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70297 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70298 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1140_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_10
  simp only [← c70296, ← c70297, ← c70298] at e_1140_10
  have hr := e_1140_10
  linear_combination hr

theorem publicBatchWrapper86_f19058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 47) = a (.wire 76 59) * a (.virt 14976) := by
  have c70299 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70300 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70301 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1140_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_11
  simp only [← c70299, ← c70300, ← c70301] at e_1140_11
  have hr := e_1140_11
  linear_combination hr

theorem publicBatchWrapper86_f19059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 51) = a (.wire 76 59) * a (.virt 14977) := by
  have c70302 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70303 := (publicBatchWrapper86_copies2196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70304 := (publicBatchWrapper86_copies2197 a h).1
  have e_1140_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_12
  simp only [← c70302, ← c70303, ← c70304] at e_1140_12
  have hr := e_1140_12
  linear_combination hr

theorem publicBatchWrapper86_f19060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 55) = a (.wire 76 59) * a (.virt 14978) := by
  have c70305 := (publicBatchWrapper86_copies2197 a h).2.1
  have c70306 := (publicBatchWrapper86_copies2197 a h).2.2.1
  have c70307 := (publicBatchWrapper86_copies2197 a h).2.2.2.1
  have e_1140_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_13
  simp only [← c70305, ← c70306, ← c70307] at e_1140_13
  have hr := e_1140_13
  linear_combination hr

theorem publicBatchWrapper86_f19061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 59) = a (.wire 76 59) * a (.virt 14979) := by
  have c70308 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.1
  have c70309 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.1
  have c70310 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.1
  have e_1140_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_14
  simp only [← c70308, ← c70309, ← c70310] at e_1140_14
  have hr := e_1140_14
  linear_combination hr

theorem publicBatchWrapper86_f19062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 63) = a (.wire 76 59) * a (.virt 14980) := by
  have c70311 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.1
  have c70312 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.1
  have c70313 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.1
  have e_1140_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_15
  simp only [← c70311, ← c70312, ← c70313] at e_1140_15
  have hr := e_1140_15
  linear_combination hr

theorem publicBatchWrapper86_f19063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 67) = a (.wire 76 59) * a (.virt 14981) := by
  have c70314 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70315 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70316 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1140_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_16
  simp only [← c70314, ← c70315, ← c70316] at e_1140_16
  have hr := e_1140_16
  linear_combination hr

theorem publicBatchWrapper86_f19064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 71) = a (.wire 76 59) * a (.virt 14982) := by
  have c70317 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70318 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70319 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1140_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_17
  simp only [← c70317, ← c70318, ← c70319] at e_1140_17
  have hr := e_1140_17
  linear_combination hr

theorem publicBatchWrapper86_f19065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 75) = a (.wire 76 59) * a (.virt 14983) := by
  have c70320 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70321 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70322 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1140_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_18
  simp only [← c70320, ← c70321, ← c70322] at e_1140_18
  have hr := e_1140_18
  linear_combination hr

theorem publicBatchWrapper86_f19066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1140 79) = a (.wire 76 59) * a (.virt 14984) := by
  have c70323 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70324 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70325 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1140_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1140_19
  simp only [← c70323, ← c70324, ← c70325] at e_1140_19
  have hr := e_1140_19
  linear_combination hr

theorem publicBatchWrapper86_f19067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 3) = a (.wire 76 59) * a (.virt 14985) := by
  have c70326 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70327 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70328 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1141_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_0
  simp only [← c70326, ← c70327, ← c70328] at e_1141_0
  have hr := e_1141_0
  linear_combination hr

theorem publicBatchWrapper86_f19068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 7) = a (.wire 76 59) * a (.virt 14986) := by
  have c70329 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70330 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70331 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1141_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_1
  simp only [← c70329, ← c70330, ← c70331] at e_1141_1
  have hr := e_1141_1
  linear_combination hr

theorem publicBatchWrapper86_f19069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 11) = a (.wire 76 59) * a (.virt 14987) := by
  have c70332 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70333 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70334 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1141_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_2
  simp only [← c70332, ← c70333, ← c70334] at e_1141_2
  have hr := e_1141_2
  linear_combination hr

theorem publicBatchWrapper86_f19070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 15) = a (.wire 76 59) * a (.virt 14988) := by
  have c70335 := (publicBatchWrapper86_copies2197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70336 := (publicBatchWrapper86_copies2198 a h).1
  have c70337 := (publicBatchWrapper86_copies2198 a h).2.1
  have e_1141_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_3
  simp only [← c70335, ← c70336, ← c70337] at e_1141_3
  have hr := e_1141_3
  linear_combination hr

theorem publicBatchWrapper86_f19071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 19) = a (.wire 76 59) * a (.virt 14989) := by
  have c70338 := (publicBatchWrapper86_copies2198 a h).2.2.1
  have c70339 := (publicBatchWrapper86_copies2198 a h).2.2.2.1
  have c70340 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.1
  have e_1141_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_4
  simp only [← c70338, ← c70339, ← c70340] at e_1141_4
  have hr := e_1141_4
  linear_combination hr

theorem publicBatchWrapper86_f19072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 23) = a (.wire 76 59) * a (.virt 14990) := by
  have c70341 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.1
  have c70342 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.1
  have c70343 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.1
  have e_1141_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_5
  simp only [← c70341, ← c70342, ← c70343] at e_1141_5
  have hr := e_1141_5
  linear_combination hr

theorem publicBatchWrapper86_f19073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 27) = a (.wire 76 59) * a (.virt 14991) := by
  have c70344 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.1
  have c70345 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.1
  have c70346 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1141_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_6
  simp only [← c70344, ← c70345, ← c70346] at e_1141_6
  have hr := e_1141_6
  linear_combination hr

theorem publicBatchWrapper86_f19074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 31) = a (.wire 76 59) * a (.virt 14992) := by
  have c70347 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70348 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70349 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1141_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_7
  simp only [← c70347, ← c70348, ← c70349] at e_1141_7
  have hr := e_1141_7
  linear_combination hr

theorem publicBatchWrapper86_f19075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 35) = a (.wire 76 59) * a (.virt 14993) := by
  have c70350 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70351 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70352 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1141_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_8
  simp only [← c70350, ← c70351, ← c70352] at e_1141_8
  have hr := e_1141_8
  linear_combination hr

theorem publicBatchWrapper86_f19076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 39) = a (.wire 76 59) * a (.virt 14994) := by
  have c70353 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70354 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70355 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1141_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_9
  simp only [← c70353, ← c70354, ← c70355] at e_1141_9
  have hr := e_1141_9
  linear_combination hr

theorem publicBatchWrapper86_f19077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 43) = a (.wire 76 59) * a (.virt 14995) := by
  have c70356 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70357 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70358 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1141_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_10
  simp only [← c70356, ← c70357, ← c70358] at e_1141_10
  have hr := e_1141_10
  linear_combination hr

theorem publicBatchWrapper86_f19078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 47) = a (.wire 76 59) * a (.virt 14996) := by
  have c70359 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70360 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70361 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1141_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_11
  simp only [← c70359, ← c70360, ← c70361] at e_1141_11
  have hr := e_1141_11
  linear_combination hr

theorem publicBatchWrapper86_f19079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 51) = a (.wire 76 59) * a (.virt 14997) := by
  have c70362 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70363 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70364 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1141_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_12
  simp only [← c70362, ← c70363, ← c70364] at e_1141_12
  have hr := e_1141_12
  linear_combination hr

theorem publicBatchWrapper86_f19080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 55) = a (.wire 76 59) * a (.virt 14998) := by
  have c70365 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70366 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70367 := (publicBatchWrapper86_copies2198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1141_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_13
  simp only [← c70365, ← c70366, ← c70367] at e_1141_13
  have hr := e_1141_13
  linear_combination hr

theorem publicBatchWrapper86_f19081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 59) = a (.wire 76 59) * a (.virt 14999) := by
  have c70368 := (publicBatchWrapper86_copies2199 a h).1
  have c70369 := (publicBatchWrapper86_copies2199 a h).2.1
  have c70370 := (publicBatchWrapper86_copies2199 a h).2.2.1
  have e_1141_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_14
  simp only [← c70368, ← c70369, ← c70370] at e_1141_14
  have hr := e_1141_14
  linear_combination hr

theorem publicBatchWrapper86_f19082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 63) = a (.wire 76 59) * a (.virt 15000) := by
  have c70371 := (publicBatchWrapper86_copies2199 a h).2.2.2.1
  have c70372 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.1
  have c70373 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.1
  have e_1141_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_15
  simp only [← c70371, ← c70372, ← c70373] at e_1141_15
  have hr := e_1141_15
  linear_combination hr

theorem publicBatchWrapper86_f19083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 67) = a (.wire 76 59) * a (.virt 15001) := by
  have c70374 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.1
  have c70375 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.1
  have c70376 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.1
  have e_1141_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_16
  simp only [← c70374, ← c70375, ← c70376] at e_1141_16
  have hr := e_1141_16
  linear_combination hr

theorem publicBatchWrapper86_f19084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 71) = a (.wire 78 15) * a (.virt 15170) := by
  have c70377 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.1
  have c70378 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70379 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1141_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_17
  simp only [← c70377, ← c70378, ← c70379] at e_1141_17
  have hr := e_1141_17
  linear_combination hr

theorem publicBatchWrapper86_f19085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 75) = a (.wire 78 15) * a (.virt 15171) := by
  have c70380 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70381 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70382 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1141_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_18
  simp only [← c70380, ← c70381, ← c70382] at e_1141_18
  have hr := e_1141_18
  linear_combination hr

theorem publicBatchWrapper86_f19086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1141 79) = a (.wire 78 15) * a (.virt 15172) := by
  have c70383 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70384 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70385 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1141_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1141_19
  simp only [← c70383, ← c70384, ← c70385] at e_1141_19
  have hr := e_1141_19
  linear_combination hr

theorem publicBatchWrapper86_f19087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 3) = a (.wire 78 15) * a (.virt 15173) := by
  have c70386 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70387 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70388 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1142_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_0
  simp only [← c70386, ← c70387, ← c70388] at e_1142_0
  have hr := e_1142_0
  linear_combination hr

theorem publicBatchWrapper86_f19088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 7) = a (.wire 78 15) * a (.virt 15174) := by
  have c70389 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70390 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70391 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1142_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_1
  simp only [← c70389, ← c70390, ← c70391] at e_1142_1
  have hr := e_1142_1
  linear_combination hr

theorem publicBatchWrapper86_f19089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 11) = a (.wire 78 15) * a (.virt 15175) := by
  have c70392 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70393 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70394 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1142_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_2
  simp only [← c70392, ← c70393, ← c70394] at e_1142_2
  have hr := e_1142_2
  linear_combination hr

theorem publicBatchWrapper86_f19090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 15) = a (.wire 78 15) * a (.virt 15176) := by
  have c70395 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70396 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70397 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1142_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_3
  simp only [← c70395, ← c70396, ← c70397] at e_1142_3
  have hr := e_1142_3
  linear_combination hr

theorem publicBatchWrapper86_f19091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 19) = a (.wire 78 15) * a (.virt 15177) := by
  have c70398 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70399 := (publicBatchWrapper86_copies2199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70400 := (publicBatchWrapper86_copies2200 a h).1
  have e_1142_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_4
  simp only [← c70398, ← c70399, ← c70400] at e_1142_4
  have hr := e_1142_4
  linear_combination hr

theorem publicBatchWrapper86_f19092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 23) = a (.wire 78 15) * a (.virt 15178) := by
  have c70401 := (publicBatchWrapper86_copies2200 a h).2.1
  have c70402 := (publicBatchWrapper86_copies2200 a h).2.2.1
  have c70403 := (publicBatchWrapper86_copies2200 a h).2.2.2.1
  have e_1142_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_5
  simp only [← c70401, ← c70402, ← c70403] at e_1142_5
  have hr := e_1142_5
  linear_combination hr

theorem publicBatchWrapper86_f19093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 27) = a (.wire 78 15) * a (.virt 15179) := by
  have c70404 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.1
  have c70405 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.1
  have c70406 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.1
  have e_1142_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_6
  simp only [← c70404, ← c70405, ← c70406] at e_1142_6
  have hr := e_1142_6
  linear_combination hr

theorem publicBatchWrapper86_f19094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 31) = a (.wire 78 15) * a (.virt 15180) := by
  have c70407 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.1
  have c70408 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.1
  have c70409 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.1
  have e_1142_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_7
  simp only [← c70407, ← c70408, ← c70409] at e_1142_7
  have hr := e_1142_7
  linear_combination hr

theorem publicBatchWrapper86_f19095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 35) = a (.wire 78 15) * a (.virt 15181) := by
  have c70410 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70411 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70412 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1142_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_8
  simp only [← c70410, ← c70411, ← c70412] at e_1142_8
  have hr := e_1142_8
  linear_combination hr

theorem publicBatchWrapper86_f19096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 39) = a (.wire 78 15) * a (.virt 15182) := by
  have c70413 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70414 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70415 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1142_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_9
  simp only [← c70413, ← c70414, ← c70415] at e_1142_9
  have hr := e_1142_9
  linear_combination hr

theorem publicBatchWrapper86_f19097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 43) = a (.wire 78 15) * a (.virt 15183) := by
  have c70416 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70417 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70418 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1142_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_10
  simp only [← c70416, ← c70417, ← c70418] at e_1142_10
  have hr := e_1142_10
  linear_combination hr

theorem publicBatchWrapper86_f19098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 47) = a (.wire 78 15) * a (.virt 15184) := by
  have c70419 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70420 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70421 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1142_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_11
  simp only [← c70419, ← c70420, ← c70421] at e_1142_11
  have hr := e_1142_11
  linear_combination hr

theorem publicBatchWrapper86_f19099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 51) = a (.wire 78 15) * a (.virt 15185) := by
  have c70422 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70423 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70424 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1142_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_12
  simp only [← c70422, ← c70423, ← c70424] at e_1142_12
  have hr := e_1142_12
  linear_combination hr

theorem publicBatchWrapper86_f19100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 55) = a (.wire 78 15) * a (.virt 15186) := by
  have c70425 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70426 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70427 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1142_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_13
  simp only [← c70425, ← c70426, ← c70427] at e_1142_13
  have hr := e_1142_13
  linear_combination hr

theorem publicBatchWrapper86_f19101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 59) = a (.wire 78 15) * a (.virt 15187) := by
  have c70428 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70429 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70430 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1142_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_14
  simp only [← c70428, ← c70429, ← c70430] at e_1142_14
  have hr := e_1142_14
  linear_combination hr

theorem publicBatchWrapper86_f19102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 63) = a (.wire 78 15) * a (.virt 15188) := by
  have c70431 := (publicBatchWrapper86_copies2200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70432 := (publicBatchWrapper86_copies2201 a h).1
  have c70433 := (publicBatchWrapper86_copies2201 a h).2.1
  have e_1142_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_15
  simp only [← c70431, ← c70432, ← c70433] at e_1142_15
  have hr := e_1142_15
  linear_combination hr

theorem publicBatchWrapper86_f19103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 67) = a (.wire 78 15) * a (.virt 15189) := by
  have c70434 := (publicBatchWrapper86_copies2201 a h).2.2.1
  have c70435 := (publicBatchWrapper86_copies2201 a h).2.2.2.1
  have c70436 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.1
  have e_1142_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_16
  simp only [← c70434, ← c70435, ← c70436] at e_1142_16
  have hr := e_1142_16
  linear_combination hr

theorem publicBatchWrapper86_f19104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 71) = a (.wire 78 15) * a (.virt 15190) := by
  have c70437 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.1
  have c70438 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.1
  have c70439 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.1
  have e_1142_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_17
  simp only [← c70437, ← c70438, ← c70439] at e_1142_17
  have hr := e_1142_17
  linear_combination hr

theorem publicBatchWrapper86_f19105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 75) = a (.wire 78 15) * a (.virt 15191) := by
  have c70440 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.1
  have c70441 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.1
  have c70442 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1142_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_18
  simp only [← c70440, ← c70441, ← c70442] at e_1142_18
  have hr := e_1142_18
  linear_combination hr

theorem publicBatchWrapper86_f19106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1142 79) = a (.wire 78 15) * a (.virt 15192) := by
  have c70443 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70444 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70445 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1142_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1142_19
  simp only [← c70443, ← c70444, ← c70445] at e_1142_19
  have hr := e_1142_19
  linear_combination hr

theorem publicBatchWrapper86_f19107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 3) = a (.wire 78 15) * a (.virt 15193) := by
  have c70446 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70447 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70448 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1143_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_0
  simp only [← c70446, ← c70447, ← c70448] at e_1143_0
  have hr := e_1143_0
  linear_combination hr

theorem publicBatchWrapper86_f19108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 7) = a (.wire 78 15) * a (.virt 15194) := by
  have c70449 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70450 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70451 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1143_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_1
  simp only [← c70449, ← c70450, ← c70451] at e_1143_1
  have hr := e_1143_1
  linear_combination hr

theorem publicBatchWrapper86_f19109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 11) = a (.wire 78 15) * a (.virt 15195) := by
  have c70452 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70453 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70454 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1143_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_2
  simp only [← c70452, ← c70453, ← c70454] at e_1143_2
  have hr := e_1143_2
  linear_combination hr

theorem publicBatchWrapper86_f19110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 15) = a (.wire 78 15) * a (.virt 15196) := by
  have c70455 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70456 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70457 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1143_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_3
  simp only [← c70455, ← c70456, ← c70457] at e_1143_3
  have hr := e_1143_3
  linear_combination hr

theorem publicBatchWrapper86_f19111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 19) = a (.wire 78 15) * a (.virt 15197) := by
  have c70458 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70459 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70460 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1143_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_4
  simp only [← c70458, ← c70459, ← c70460] at e_1143_4
  have hr := e_1143_4
  linear_combination hr

theorem publicBatchWrapper86_f19112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 23) = a (.wire 78 15) * a (.virt 15198) := by
  have c70461 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70462 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70463 := (publicBatchWrapper86_copies2201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1143_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_5
  simp only [← c70461, ← c70462, ← c70463] at e_1143_5
  have hr := e_1143_5
  linear_combination hr

theorem publicBatchWrapper86_f19113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 27) = a (.wire 78 15) * a (.virt 15199) := by
  have c70464 := (publicBatchWrapper86_copies2202 a h).1
  have c70465 := (publicBatchWrapper86_copies2202 a h).2.1
  have c70466 := (publicBatchWrapper86_copies2202 a h).2.2.1
  have e_1143_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_6
  simp only [← c70464, ← c70465, ← c70466] at e_1143_6
  have hr := e_1143_6
  linear_combination hr

theorem publicBatchWrapper86_f19114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 31) = a (.wire 78 15) * a (.virt 15200) := by
  have c70467 := (publicBatchWrapper86_copies2202 a h).2.2.2.1
  have c70468 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.1
  have c70469 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.1
  have e_1143_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_7
  simp only [← c70467, ← c70468, ← c70469] at e_1143_7
  have hr := e_1143_7
  linear_combination hr

theorem publicBatchWrapper86_f19115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 35) = a (.wire 78 15) * a (.virt 15201) := by
  have c70470 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.1
  have c70471 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.1
  have c70472 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.1
  have e_1143_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_8
  simp only [← c70470, ← c70471, ← c70472] at e_1143_8
  have hr := e_1143_8
  linear_combination hr

theorem publicBatchWrapper86_f19116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 39) = a (.wire 78 51) * a (.virt 15370) := by
  have c70473 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.1
  have c70474 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70475 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1143_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_9
  simp only [← c70473, ← c70474, ← c70475] at e_1143_9
  have hr := e_1143_9
  linear_combination hr

theorem publicBatchWrapper86_f19117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 43) = a (.wire 78 51) * a (.virt 15371) := by
  have c70476 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70477 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70478 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1143_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_10
  simp only [← c70476, ← c70477, ← c70478] at e_1143_10
  have hr := e_1143_10
  linear_combination hr

theorem publicBatchWrapper86_f19118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 47) = a (.wire 78 51) * a (.virt 15372) := by
  have c70479 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70480 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70481 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1143_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_11
  simp only [← c70479, ← c70480, ← c70481] at e_1143_11
  have hr := e_1143_11
  linear_combination hr

theorem publicBatchWrapper86_f19119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 51) = a (.wire 78 51) * a (.virt 15373) := by
  have c70482 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70483 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70484 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1143_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_12
  simp only [← c70482, ← c70483, ← c70484] at e_1143_12
  have hr := e_1143_12
  linear_combination hr

theorem publicBatchWrapper86_f19120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 55) = a (.wire 78 51) * a (.virt 15374) := by
  have c70485 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70486 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70487 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1143_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_13
  simp only [← c70485, ← c70486, ← c70487] at e_1143_13
  have hr := e_1143_13
  linear_combination hr

theorem publicBatchWrapper86_f19121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 59) = a (.wire 78 51) * a (.virt 15375) := by
  have c70488 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70489 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70490 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1143_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_14
  simp only [← c70488, ← c70489, ← c70490] at e_1143_14
  have hr := e_1143_14
  linear_combination hr

theorem publicBatchWrapper86_f19122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 63) = a (.wire 78 51) * a (.virt 15376) := by
  have c70491 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70492 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70493 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1143_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_15
  simp only [← c70491, ← c70492, ← c70493] at e_1143_15
  have hr := e_1143_15
  linear_combination hr

theorem publicBatchWrapper86_f19123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 67) = a (.wire 78 51) * a (.virt 15377) := by
  have c70494 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70495 := (publicBatchWrapper86_copies2202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70496 := (publicBatchWrapper86_copies2203 a h).1
  have e_1143_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_16
  simp only [← c70494, ← c70495, ← c70496] at e_1143_16
  have hr := e_1143_16
  linear_combination hr

theorem publicBatchWrapper86_f19124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 71) = a (.wire 78 51) * a (.virt 15378) := by
  have c70497 := (publicBatchWrapper86_copies2203 a h).2.1
  have c70498 := (publicBatchWrapper86_copies2203 a h).2.2.1
  have c70499 := (publicBatchWrapper86_copies2203 a h).2.2.2.1
  have e_1143_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_17
  simp only [← c70497, ← c70498, ← c70499] at e_1143_17
  have hr := e_1143_17
  linear_combination hr

theorem publicBatchWrapper86_f19125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 75) = a (.wire 78 51) * a (.virt 15379) := by
  have c70500 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.1
  have c70501 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.1
  have c70502 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.1
  have e_1143_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_18
  simp only [← c70500, ← c70501, ← c70502] at e_1143_18
  have hr := e_1143_18
  linear_combination hr

theorem publicBatchWrapper86_f19126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1143 79) = a (.wire 78 51) * a (.virt 15380) := by
  have c70503 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.1
  have c70504 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.1
  have c70505 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.1
  have e_1143_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1143_19
  simp only [← c70503, ← c70504, ← c70505] at e_1143_19
  have hr := e_1143_19
  linear_combination hr

theorem publicBatchWrapper86_f19127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 3) = a (.wire 78 51) * a (.virt 15381) := by
  have c70506 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70507 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70508 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1144_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_0
  simp only [← c70506, ← c70507, ← c70508] at e_1144_0
  have hr := e_1144_0
  linear_combination hr

theorem publicBatchWrapper86_f19128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 7) = a (.wire 78 51) * a (.virt 15382) := by
  have c70509 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70510 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70511 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1144_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_1
  simp only [← c70509, ← c70510, ← c70511] at e_1144_1
  have hr := e_1144_1
  linear_combination hr

theorem publicBatchWrapper86_f19129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 11) = a (.wire 78 51) * a (.virt 15383) := by
  have c70512 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70513 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70514 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1144_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_2
  simp only [← c70512, ← c70513, ← c70514] at e_1144_2
  have hr := e_1144_2
  linear_combination hr

theorem publicBatchWrapper86_f19130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 15) = a (.wire 78 51) * a (.virt 15384) := by
  have c70515 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70516 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70517 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1144_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_3
  simp only [← c70515, ← c70516, ← c70517] at e_1144_3
  have hr := e_1144_3
  linear_combination hr

theorem publicBatchWrapper86_f19131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 19) = a (.wire 78 51) * a (.virt 15385) := by
  have c70518 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70519 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70520 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1144_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_4
  simp only [← c70518, ← c70519, ← c70520] at e_1144_4
  have hr := e_1144_4
  linear_combination hr

theorem publicBatchWrapper86_f19132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 23) = a (.wire 78 51) * a (.virt 15386) := by
  have c70521 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70522 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70523 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1144_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_5
  simp only [← c70521, ← c70522, ← c70523] at e_1144_5
  have hr := e_1144_5
  linear_combination hr

theorem publicBatchWrapper86_f19133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 27) = a (.wire 78 51) * a (.virt 15387) := by
  have c70524 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70525 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70526 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1144_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_6
  simp only [← c70524, ← c70525, ← c70526] at e_1144_6
  have hr := e_1144_6
  linear_combination hr

theorem publicBatchWrapper86_f19134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 31) = a (.wire 78 51) * a (.virt 15388) := by
  have c70527 := (publicBatchWrapper86_copies2203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70528 := (publicBatchWrapper86_copies2204 a h).1
  have c70529 := (publicBatchWrapper86_copies2204 a h).2.1
  have e_1144_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_7
  simp only [← c70527, ← c70528, ← c70529] at e_1144_7
  have hr := e_1144_7
  linear_combination hr

theorem publicBatchWrapper86_f19135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 35) = a (.wire 78 51) * a (.virt 15389) := by
  have c70530 := (publicBatchWrapper86_copies2204 a h).2.2.1
  have c70531 := (publicBatchWrapper86_copies2204 a h).2.2.2.1
  have c70532 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.1
  have e_1144_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_8
  simp only [← c70530, ← c70531, ← c70532] at e_1144_8
  have hr := e_1144_8
  linear_combination hr

theorem publicBatchWrapper86_f19136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 39) = a (.wire 78 51) * a (.virt 15390) := by
  have c70533 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.1
  have c70534 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.1
  have c70535 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.1
  have e_1144_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_9
  simp only [← c70533, ← c70534, ← c70535] at e_1144_9
  have hr := e_1144_9
  linear_combination hr

theorem publicBatchWrapper86_f19137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 43) = a (.wire 78 51) * a (.virt 15391) := by
  have c70536 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.1
  have c70537 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.1
  have c70538 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1144_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_10
  simp only [← c70536, ← c70537, ← c70538] at e_1144_10
  have hr := e_1144_10
  linear_combination hr

theorem publicBatchWrapper86_f19138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 47) = a (.wire 78 51) * a (.virt 15392) := by
  have c70539 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70540 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70541 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1144_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_11
  simp only [← c70539, ← c70540, ← c70541] at e_1144_11
  have hr := e_1144_11
  linear_combination hr

theorem publicBatchWrapper86_f19139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 51) = a (.wire 78 51) * a (.virt 15393) := by
  have c70542 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70543 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70544 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1144_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_12
  simp only [← c70542, ← c70543, ← c70544] at e_1144_12
  have hr := e_1144_12
  linear_combination hr

theorem publicBatchWrapper86_f19140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 55) = a (.wire 78 51) * a (.virt 15394) := by
  have c70545 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70546 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70547 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1144_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_13
  simp only [← c70545, ← c70546, ← c70547] at e_1144_13
  have hr := e_1144_13
  linear_combination hr

theorem publicBatchWrapper86_f19141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 59) = a (.wire 78 51) * a (.virt 15395) := by
  have c70548 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70549 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70550 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1144_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_14
  simp only [← c70548, ← c70549, ← c70550] at e_1144_14
  have hr := e_1144_14
  linear_combination hr

theorem publicBatchWrapper86_f19142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 63) = a (.wire 78 51) * a (.virt 15396) := by
  have c70551 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70552 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70553 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1144_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_15
  simp only [← c70551, ← c70552, ← c70553] at e_1144_15
  have hr := e_1144_15
  linear_combination hr

theorem publicBatchWrapper86_f19143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 67) = a (.wire 78 51) * a (.virt 15397) := by
  have c70554 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70555 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70556 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1144_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_16
  simp only [← c70554, ← c70555, ← c70556] at e_1144_16
  have hr := e_1144_16
  linear_combination hr

theorem publicBatchWrapper86_f19144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 71) = a (.wire 78 51) * a (.virt 15398) := by
  have c70557 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70558 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70559 := (publicBatchWrapper86_copies2204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1144_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_17
  simp only [← c70557, ← c70558, ← c70559] at e_1144_17
  have hr := e_1144_17
  linear_combination hr

theorem publicBatchWrapper86_f19145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 75) = a (.wire 78 51) * a (.virt 15399) := by
  have c70560 := (publicBatchWrapper86_copies2205 a h).1
  have c70561 := (publicBatchWrapper86_copies2205 a h).2.1
  have c70562 := (publicBatchWrapper86_copies2205 a h).2.2.1
  have e_1144_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_18
  simp only [← c70560, ← c70561, ← c70562] at e_1144_18
  have hr := e_1144_18
  linear_combination hr

theorem publicBatchWrapper86_f19146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1144 79) = a (.wire 78 51) * a (.virt 15400) := by
  have c70563 := (publicBatchWrapper86_copies2205 a h).2.2.2.1
  have c70564 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.1
  have c70565 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.1
  have e_1144_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1144_19
  simp only [← c70563, ← c70564, ← c70565] at e_1144_19
  have hr := e_1144_19
  linear_combination hr

theorem publicBatchWrapper86_f19147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 3) = a (.wire 78 51) * a (.virt 15401) := by
  have c70566 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.1
  have c70567 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.1
  have c70568 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.1
  have e_1145_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_0
  simp only [← c70566, ← c70567, ← c70568] at e_1145_0
  have hr := e_1145_0
  linear_combination hr

theorem publicBatchWrapper86_f19148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 7) = a (.wire 80 7) * a (.virt 15570) := by
  have c70569 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.1
  have c70570 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70571 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1145_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_1
  simp only [← c70569, ← c70570, ← c70571] at e_1145_1
  have hr := e_1145_1
  linear_combination hr

theorem publicBatchWrapper86_f19149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 11) = a (.wire 80 7) * a (.virt 15571) := by
  have c70572 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70573 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70574 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1145_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_2
  simp only [← c70572, ← c70573, ← c70574] at e_1145_2
  have hr := e_1145_2
  linear_combination hr

theorem publicBatchWrapper86_f19150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 15) = a (.wire 80 7) * a (.virt 15572) := by
  have c70575 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70576 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70577 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1145_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_3
  simp only [← c70575, ← c70576, ← c70577] at e_1145_3
  have hr := e_1145_3
  linear_combination hr

theorem publicBatchWrapper86_f19151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 19) = a (.wire 80 7) * a (.virt 15573) := by
  have c70578 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70579 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70580 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1145_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_4
  simp only [← c70578, ← c70579, ← c70580] at e_1145_4
  have hr := e_1145_4
  linear_combination hr

theorem publicBatchWrapper86_f19152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 23) = a (.wire 80 7) * a (.virt 15574) := by
  have c70581 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70582 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70583 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1145_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_5
  simp only [← c70581, ← c70582, ← c70583] at e_1145_5
  have hr := e_1145_5
  linear_combination hr

theorem publicBatchWrapper86_f19153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 27) = a (.wire 80 7) * a (.virt 15575) := by
  have c70584 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70585 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70586 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1145_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_6
  simp only [← c70584, ← c70585, ← c70586] at e_1145_6
  have hr := e_1145_6
  linear_combination hr

theorem publicBatchWrapper86_f19154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 31) = a (.wire 80 7) * a (.virt 15576) := by
  have c70587 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70588 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70589 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1145_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_7
  simp only [← c70587, ← c70588, ← c70589] at e_1145_7
  have hr := e_1145_7
  linear_combination hr

theorem publicBatchWrapper86_f19155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 35) = a (.wire 80 7) * a (.virt 15577) := by
  have c70590 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70591 := (publicBatchWrapper86_copies2205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70592 := (publicBatchWrapper86_copies2206 a h).1
  have e_1145_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_8
  simp only [← c70590, ← c70591, ← c70592] at e_1145_8
  have hr := e_1145_8
  linear_combination hr

theorem publicBatchWrapper86_f19156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 39) = a (.wire 80 7) * a (.virt 15578) := by
  have c70593 := (publicBatchWrapper86_copies2206 a h).2.1
  have c70594 := (publicBatchWrapper86_copies2206 a h).2.2.1
  have c70595 := (publicBatchWrapper86_copies2206 a h).2.2.2.1
  have e_1145_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_9
  simp only [← c70593, ← c70594, ← c70595] at e_1145_9
  have hr := e_1145_9
  linear_combination hr

theorem publicBatchWrapper86_f19157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 43) = a (.wire 80 7) * a (.virt 15579) := by
  have c70596 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.1
  have c70597 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.1
  have c70598 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.1
  have e_1145_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_10
  simp only [← c70596, ← c70597, ← c70598] at e_1145_10
  have hr := e_1145_10
  linear_combination hr

theorem publicBatchWrapper86_f19158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 47) = a (.wire 80 7) * a (.virt 15580) := by
  have c70599 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.1
  have c70600 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.1
  have c70601 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.1
  have e_1145_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_11
  simp only [← c70599, ← c70600, ← c70601] at e_1145_11
  have hr := e_1145_11
  linear_combination hr

theorem publicBatchWrapper86_f19159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 51) = a (.wire 80 7) * a (.virt 15581) := by
  have c70602 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70603 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70604 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1145_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_12
  simp only [← c70602, ← c70603, ← c70604] at e_1145_12
  have hr := e_1145_12
  linear_combination hr

theorem publicBatchWrapper86_f19160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 55) = a (.wire 80 7) * a (.virt 15582) := by
  have c70605 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70606 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70607 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1145_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_13
  simp only [← c70605, ← c70606, ← c70607] at e_1145_13
  have hr := e_1145_13
  linear_combination hr

theorem publicBatchWrapper86_f19161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 59) = a (.wire 80 7) * a (.virt 15583) := by
  have c70608 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70609 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70610 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1145_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_14
  simp only [← c70608, ← c70609, ← c70610] at e_1145_14
  have hr := e_1145_14
  linear_combination hr

theorem publicBatchWrapper86_f19162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 63) = a (.wire 80 7) * a (.virt 15584) := by
  have c70611 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70612 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70613 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1145_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_15
  simp only [← c70611, ← c70612, ← c70613] at e_1145_15
  have hr := e_1145_15
  linear_combination hr

theorem publicBatchWrapper86_f19163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 67) = a (.wire 80 7) * a (.virt 15585) := by
  have c70614 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70615 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70616 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1145_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_16
  simp only [← c70614, ← c70615, ← c70616] at e_1145_16
  have hr := e_1145_16
  linear_combination hr

theorem publicBatchWrapper86_f19164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 71) = a (.wire 80 7) * a (.virt 15586) := by
  have c70617 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70618 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70619 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1145_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_17
  simp only [← c70617, ← c70618, ← c70619] at e_1145_17
  have hr := e_1145_17
  linear_combination hr

theorem publicBatchWrapper86_f19165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 75) = a (.wire 80 7) * a (.virt 15587) := by
  have c70620 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70621 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70622 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1145_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_18
  simp only [← c70620, ← c70621, ← c70622] at e_1145_18
  have hr := e_1145_18
  linear_combination hr

theorem publicBatchWrapper86_f19166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1145 79) = a (.wire 80 7) * a (.virt 15588) := by
  have c70623 := (publicBatchWrapper86_copies2206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70624 := (publicBatchWrapper86_copies2207 a h).1
  have c70625 := (publicBatchWrapper86_copies2207 a h).2.1
  have e_1145_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1145_19
  simp only [← c70623, ← c70624, ← c70625] at e_1145_19
  have hr := e_1145_19
  linear_combination hr

theorem publicBatchWrapper86_f19167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 3) = a (.wire 80 7) * a (.virt 15589) := by
  have c70626 := (publicBatchWrapper86_copies2207 a h).2.2.1
  have c70627 := (publicBatchWrapper86_copies2207 a h).2.2.2.1
  have c70628 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.1
  have e_1146_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_0
  simp only [← c70626, ← c70627, ← c70628] at e_1146_0
  have hr := e_1146_0
  linear_combination hr

theorem publicBatchWrapper86_f19168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 7) = a (.wire 80 7) * a (.virt 15590) := by
  have c70629 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.1
  have c70630 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.1
  have c70631 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.1
  have e_1146_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_1
  simp only [← c70629, ← c70630, ← c70631] at e_1146_1
  have hr := e_1146_1
  linear_combination hr

theorem publicBatchWrapper86_f19169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 11) = a (.wire 80 7) * a (.virt 15591) := by
  have c70632 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.1
  have c70633 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.1
  have c70634 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1146_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_2
  simp only [← c70632, ← c70633, ← c70634] at e_1146_2
  have hr := e_1146_2
  linear_combination hr

theorem publicBatchWrapper86_f19170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 15) = a (.wire 80 7) * a (.virt 15592) := by
  have c70635 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70636 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70637 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1146_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_3
  simp only [← c70635, ← c70636, ← c70637] at e_1146_3
  have hr := e_1146_3
  linear_combination hr

theorem publicBatchWrapper86_f19171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 19) = a (.wire 80 7) * a (.virt 15593) := by
  have c70638 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70639 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70640 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1146_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_4
  simp only [← c70638, ← c70639, ← c70640] at e_1146_4
  have hr := e_1146_4
  linear_combination hr

theorem publicBatchWrapper86_f19172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 23) = a (.wire 80 7) * a (.virt 15594) := by
  have c70641 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70642 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70643 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1146_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_5
  simp only [← c70641, ← c70642, ← c70643] at e_1146_5
  have hr := e_1146_5
  linear_combination hr

theorem publicBatchWrapper86_f19173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 27) = a (.wire 80 7) * a (.virt 15595) := by
  have c70644 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70645 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70646 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1146_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_6
  simp only [← c70644, ← c70645, ← c70646] at e_1146_6
  have hr := e_1146_6
  linear_combination hr

theorem publicBatchWrapper86_f19174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 31) = a (.wire 80 7) * a (.virt 15596) := by
  have c70647 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70648 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70649 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1146_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_7
  simp only [← c70647, ← c70648, ← c70649] at e_1146_7
  have hr := e_1146_7
  linear_combination hr

theorem publicBatchWrapper86_f19175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 35) = a (.wire 80 7) * a (.virt 15597) := by
  have c70650 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70651 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70652 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1146_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_8
  simp only [← c70650, ← c70651, ← c70652] at e_1146_8
  have hr := e_1146_8
  linear_combination hr

theorem publicBatchWrapper86_f19176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 39) = a (.wire 80 7) * a (.virt 15598) := by
  have c70653 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70654 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70655 := (publicBatchWrapper86_copies2207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1146_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_9
  simp only [← c70653, ← c70654, ← c70655] at e_1146_9
  have hr := e_1146_9
  linear_combination hr

theorem publicBatchWrapper86_f19177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 43) = a (.wire 80 7) * a (.virt 15599) := by
  have c70656 := (publicBatchWrapper86_copies2208 a h).1
  have c70657 := (publicBatchWrapper86_copies2208 a h).2.1
  have c70658 := (publicBatchWrapper86_copies2208 a h).2.2.1
  have e_1146_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_10
  simp only [← c70656, ← c70657, ← c70658] at e_1146_10
  have hr := e_1146_10
  linear_combination hr

theorem publicBatchWrapper86_f19178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 47) = a (.wire 80 7) * a (.virt 15600) := by
  have c70659 := (publicBatchWrapper86_copies2208 a h).2.2.2.1
  have c70660 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.1
  have c70661 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.1
  have e_1146_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_11
  simp only [← c70659, ← c70660, ← c70661] at e_1146_11
  have hr := e_1146_11
  linear_combination hr

theorem publicBatchWrapper86_f19179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 51) = a (.wire 80 7) * a (.virt 15601) := by
  have c70662 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.1
  have c70663 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.1
  have c70664 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.1
  have e_1146_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_12
  simp only [← c70662, ← c70663, ← c70664] at e_1146_12
  have hr := e_1146_12
  linear_combination hr

theorem publicBatchWrapper86_f19180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 55) = a (.wire 80 43) * a (.virt 15770) := by
  have c70665 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.1
  have c70666 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70667 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1146_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_13
  simp only [← c70665, ← c70666, ← c70667] at e_1146_13
  have hr := e_1146_13
  linear_combination hr

theorem publicBatchWrapper86_f19181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 59) = a (.wire 80 43) * a (.virt 15771) := by
  have c70668 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70669 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70670 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1146_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_14
  simp only [← c70668, ← c70669, ← c70670] at e_1146_14
  have hr := e_1146_14
  linear_combination hr

theorem publicBatchWrapper86_f19182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 63) = a (.wire 80 43) * a (.virt 15772) := by
  have c70671 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70672 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70673 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1146_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_15
  simp only [← c70671, ← c70672, ← c70673] at e_1146_15
  have hr := e_1146_15
  linear_combination hr

theorem publicBatchWrapper86_f19183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 67) = a (.wire 80 43) * a (.virt 15773) := by
  have c70674 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70675 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70676 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1146_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_16
  simp only [← c70674, ← c70675, ← c70676] at e_1146_16
  have hr := e_1146_16
  linear_combination hr

theorem publicBatchWrapper86_f19184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 71) = a (.wire 80 43) * a (.virt 15774) := by
  have c70677 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70678 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70679 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1146_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_17
  simp only [← c70677, ← c70678, ← c70679] at e_1146_17
  have hr := e_1146_17
  linear_combination hr

theorem publicBatchWrapper86_f19185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 75) = a (.wire 80 43) * a (.virt 15775) := by
  have c70680 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70681 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70682 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1146_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_18
  simp only [← c70680, ← c70681, ← c70682] at e_1146_18
  have hr := e_1146_18
  linear_combination hr

theorem publicBatchWrapper86_f19186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1146 79) = a (.wire 80 43) * a (.virt 15776) := by
  have c70683 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70684 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70685 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1146_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1146_19
  simp only [← c70683, ← c70684, ← c70685] at e_1146_19
  have hr := e_1146_19
  linear_combination hr

theorem publicBatchWrapper86_f19187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 3) = a (.wire 80 43) * a (.virt 15777) := by
  have c70686 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70687 := (publicBatchWrapper86_copies2208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70688 := (publicBatchWrapper86_copies2209 a h).1
  have e_1147_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_0
  simp only [← c70686, ← c70687, ← c70688] at e_1147_0
  have hr := e_1147_0
  linear_combination hr

theorem publicBatchWrapper86_f19188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 7) = a (.wire 80 43) * a (.virt 15778) := by
  have c70689 := (publicBatchWrapper86_copies2209 a h).2.1
  have c70690 := (publicBatchWrapper86_copies2209 a h).2.2.1
  have c70691 := (publicBatchWrapper86_copies2209 a h).2.2.2.1
  have e_1147_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_1
  simp only [← c70689, ← c70690, ← c70691] at e_1147_1
  have hr := e_1147_1
  linear_combination hr

theorem publicBatchWrapper86_f19189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 11) = a (.wire 80 43) * a (.virt 15779) := by
  have c70692 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.1
  have c70693 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.1
  have c70694 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.1
  have e_1147_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_2
  simp only [← c70692, ← c70693, ← c70694] at e_1147_2
  have hr := e_1147_2
  linear_combination hr

theorem publicBatchWrapper86_f19190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 15) = a (.wire 80 43) * a (.virt 15780) := by
  have c70695 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.1
  have c70696 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.1
  have c70697 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.1
  have e_1147_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_3
  simp only [← c70695, ← c70696, ← c70697] at e_1147_3
  have hr := e_1147_3
  linear_combination hr

theorem publicBatchWrapper86_f19191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 19) = a (.wire 80 43) * a (.virt 15781) := by
  have c70698 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70699 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70700 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1147_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_4
  simp only [← c70698, ← c70699, ← c70700] at e_1147_4
  have hr := e_1147_4
  linear_combination hr

theorem publicBatchWrapper86_f19192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 23) = a (.wire 80 43) * a (.virt 15782) := by
  have c70701 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70702 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70703 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1147_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_5
  simp only [← c70701, ← c70702, ← c70703] at e_1147_5
  have hr := e_1147_5
  linear_combination hr

theorem publicBatchWrapper86_f19193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 27) = a (.wire 80 43) * a (.virt 15783) := by
  have c70704 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70705 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70706 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1147_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_6
  simp only [← c70704, ← c70705, ← c70706] at e_1147_6
  have hr := e_1147_6
  linear_combination hr

theorem publicBatchWrapper86_f19194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 31) = a (.wire 80 43) * a (.virt 15784) := by
  have c70707 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70708 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70709 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1147_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_7
  simp only [← c70707, ← c70708, ← c70709] at e_1147_7
  have hr := e_1147_7
  linear_combination hr

theorem publicBatchWrapper86_f19195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 35) = a (.wire 80 43) * a (.virt 15785) := by
  have c70710 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70711 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70712 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1147_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_8
  simp only [← c70710, ← c70711, ← c70712] at e_1147_8
  have hr := e_1147_8
  linear_combination hr

theorem publicBatchWrapper86_f19196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 39) = a (.wire 80 43) * a (.virt 15786) := by
  have c70713 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70714 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70715 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1147_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_9
  simp only [← c70713, ← c70714, ← c70715] at e_1147_9
  have hr := e_1147_9
  linear_combination hr

theorem publicBatchWrapper86_f19197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 43) = a (.wire 80 43) * a (.virt 15787) := by
  have c70716 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70717 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70718 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1147_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_10
  simp only [← c70716, ← c70717, ← c70718] at e_1147_10
  have hr := e_1147_10
  linear_combination hr

theorem publicBatchWrapper86_f19198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 47) = a (.wire 80 43) * a (.virt 15788) := by
  have c70719 := (publicBatchWrapper86_copies2209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70720 := (publicBatchWrapper86_copies2210 a h).1
  have c70721 := (publicBatchWrapper86_copies2210 a h).2.1
  have e_1147_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_11
  simp only [← c70719, ← c70720, ← c70721] at e_1147_11
  have hr := e_1147_11
  linear_combination hr

theorem publicBatchWrapper86_f19199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 51) = a (.wire 80 43) * a (.virt 15789) := by
  have c70722 := (publicBatchWrapper86_copies2210 a h).2.2.1
  have c70723 := (publicBatchWrapper86_copies2210 a h).2.2.2.1
  have c70724 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.1
  have e_1147_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_12
  simp only [← c70722, ← c70723, ← c70724] at e_1147_12
  have hr := e_1147_12
  linear_combination hr

theorem publicBatchWrapper86_f19200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 55) = a (.wire 80 43) * a (.virt 15790) := by
  have c70725 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.1
  have c70726 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.1
  have c70727 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.1
  have e_1147_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_13
  simp only [← c70725, ← c70726, ← c70727] at e_1147_13
  have hr := e_1147_13
  linear_combination hr

theorem publicBatchWrapper86_f19201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 59) = a (.wire 80 43) * a (.virt 15791) := by
  have c70728 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.1
  have c70729 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.1
  have c70730 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1147_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_14
  simp only [← c70728, ← c70729, ← c70730] at e_1147_14
  have hr := e_1147_14
  linear_combination hr

theorem publicBatchWrapper86_f19202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 63) = a (.wire 80 43) * a (.virt 15792) := by
  have c70731 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70732 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70733 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1147_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_15
  simp only [← c70731, ← c70732, ← c70733] at e_1147_15
  have hr := e_1147_15
  linear_combination hr

theorem publicBatchWrapper86_f19203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 67) = a (.wire 80 43) * a (.virt 15793) := by
  have c70734 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70735 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70736 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1147_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_16
  simp only [← c70734, ← c70735, ← c70736] at e_1147_16
  have hr := e_1147_16
  linear_combination hr

theorem publicBatchWrapper86_f19204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 71) = a (.wire 80 43) * a (.virt 15794) := by
  have c70737 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70738 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70739 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1147_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_17
  simp only [← c70737, ← c70738, ← c70739] at e_1147_17
  have hr := e_1147_17
  linear_combination hr

theorem publicBatchWrapper86_f19205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 75) = a (.wire 80 43) * a (.virt 15795) := by
  have c70740 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70741 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70742 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1147_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_18
  simp only [← c70740, ← c70741, ← c70742] at e_1147_18
  have hr := e_1147_18
  linear_combination hr

theorem publicBatchWrapper86_f19206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1147 79) = a (.wire 80 43) * a (.virt 15796) := by
  have c70743 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70744 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70745 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1147_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1147_19
  simp only [← c70743, ← c70744, ← c70745] at e_1147_19
  have hr := e_1147_19
  linear_combination hr

theorem publicBatchWrapper86_f19207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 3) = a (.wire 80 43) * a (.virt 15797) := by
  have c70746 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70747 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70748 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1148_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_0
  simp only [← c70746, ← c70747, ← c70748] at e_1148_0
  have hr := e_1148_0
  linear_combination hr

theorem publicBatchWrapper86_f19208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 7) = a (.wire 80 43) * a (.virt 15798) := by
  have c70749 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70750 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70751 := (publicBatchWrapper86_copies2210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1148_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_1
  simp only [← c70749, ← c70750, ← c70751] at e_1148_1
  have hr := e_1148_1
  linear_combination hr

theorem publicBatchWrapper86_f19209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 11) = a (.wire 80 43) * a (.virt 15799) := by
  have c70752 := (publicBatchWrapper86_copies2211 a h).1
  have c70753 := (publicBatchWrapper86_copies2211 a h).2.1
  have c70754 := (publicBatchWrapper86_copies2211 a h).2.2.1
  have e_1148_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_2
  simp only [← c70752, ← c70753, ← c70754] at e_1148_2
  have hr := e_1148_2
  linear_combination hr

theorem publicBatchWrapper86_f19210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 15) = a (.wire 80 43) * a (.virt 15800) := by
  have c70755 := (publicBatchWrapper86_copies2211 a h).2.2.2.1
  have c70756 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.1
  have c70757 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.1
  have e_1148_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_3
  simp only [← c70755, ← c70756, ← c70757] at e_1148_3
  have hr := e_1148_3
  linear_combination hr

theorem publicBatchWrapper86_f19211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 19) = a (.wire 80 43) * a (.virt 15801) := by
  have c70758 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.1
  have c70759 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.1
  have c70760 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.1
  have e_1148_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_4
  simp only [← c70758, ← c70759, ← c70760] at e_1148_4
  have hr := e_1148_4
  linear_combination hr

theorem publicBatchWrapper86_f19212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 23) = a (.wire 80 79) * a (.virt 15970) := by
  have c70761 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.1
  have c70762 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70763 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1148_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_5
  simp only [← c70761, ← c70762, ← c70763] at e_1148_5
  have hr := e_1148_5
  linear_combination hr

theorem publicBatchWrapper86_f19213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 27) = a (.wire 80 79) * a (.virt 15971) := by
  have c70764 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70765 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70766 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1148_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_6
  simp only [← c70764, ← c70765, ← c70766] at e_1148_6
  have hr := e_1148_6
  linear_combination hr

theorem publicBatchWrapper86_f19214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 31) = a (.wire 80 79) * a (.virt 15972) := by
  have c70767 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70768 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70769 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1148_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_7
  simp only [← c70767, ← c70768, ← c70769] at e_1148_7
  have hr := e_1148_7
  linear_combination hr

theorem publicBatchWrapper86_f19215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 35) = a (.wire 80 79) * a (.virt 15973) := by
  have c70770 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70771 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70772 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1148_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_8
  simp only [← c70770, ← c70771, ← c70772] at e_1148_8
  have hr := e_1148_8
  linear_combination hr

theorem publicBatchWrapper86_f19216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 39) = a (.wire 80 79) * a (.virt 15974) := by
  have c70773 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70774 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70775 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1148_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_9
  simp only [← c70773, ← c70774, ← c70775] at e_1148_9
  have hr := e_1148_9
  linear_combination hr

theorem publicBatchWrapper86_f19217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 43) = a (.wire 80 79) * a (.virt 15975) := by
  have c70776 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70777 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70778 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1148_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_10
  simp only [← c70776, ← c70777, ← c70778] at e_1148_10
  have hr := e_1148_10
  linear_combination hr

theorem publicBatchWrapper86_f19218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 47) = a (.wire 80 79) * a (.virt 15976) := by
  have c70779 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70780 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70781 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1148_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_11
  simp only [← c70779, ← c70780, ← c70781] at e_1148_11
  have hr := e_1148_11
  linear_combination hr

theorem publicBatchWrapper86_f19219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 51) = a (.wire 80 79) * a (.virt 15977) := by
  have c70782 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70783 := (publicBatchWrapper86_copies2211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70784 := (publicBatchWrapper86_copies2212 a h).1
  have e_1148_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_12
  simp only [← c70782, ← c70783, ← c70784] at e_1148_12
  have hr := e_1148_12
  linear_combination hr

theorem publicBatchWrapper86_f19220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 55) = a (.wire 80 79) * a (.virt 15978) := by
  have c70785 := (publicBatchWrapper86_copies2212 a h).2.1
  have c70786 := (publicBatchWrapper86_copies2212 a h).2.2.1
  have c70787 := (publicBatchWrapper86_copies2212 a h).2.2.2.1
  have e_1148_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_13
  simp only [← c70785, ← c70786, ← c70787] at e_1148_13
  have hr := e_1148_13
  linear_combination hr

theorem publicBatchWrapper86_f19221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 59) = a (.wire 80 79) * a (.virt 15979) := by
  have c70788 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.1
  have c70789 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.1
  have c70790 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.1
  have e_1148_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_14
  simp only [← c70788, ← c70789, ← c70790] at e_1148_14
  have hr := e_1148_14
  linear_combination hr

theorem publicBatchWrapper86_f19222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 63) = a (.wire 80 79) * a (.virt 15980) := by
  have c70791 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.1
  have c70792 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.1
  have c70793 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.1
  have e_1148_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_15
  simp only [← c70791, ← c70792, ← c70793] at e_1148_15
  have hr := e_1148_15
  linear_combination hr

theorem publicBatchWrapper86_f19223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 67) = a (.wire 80 79) * a (.virt 15981) := by
  have c70794 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70795 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70796 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1148_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_16
  simp only [← c70794, ← c70795, ← c70796] at e_1148_16
  have hr := e_1148_16
  linear_combination hr

theorem publicBatchWrapper86_f19224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 71) = a (.wire 80 79) * a (.virt 15982) := by
  have c70797 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70798 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70799 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1148_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_17
  simp only [← c70797, ← c70798, ← c70799] at e_1148_17
  have hr := e_1148_17
  linear_combination hr

theorem publicBatchWrapper86_f19225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 75) = a (.wire 80 79) * a (.virt 15983) := by
  have c70800 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70801 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70802 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1148_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_18
  simp only [← c70800, ← c70801, ← c70802] at e_1148_18
  have hr := e_1148_18
  linear_combination hr

theorem publicBatchWrapper86_f19226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1148 79) = a (.wire 80 79) * a (.virt 15984) := by
  have c70803 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70804 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70805 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1148_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1148_19
  simp only [← c70803, ← c70804, ← c70805] at e_1148_19
  have hr := e_1148_19
  linear_combination hr

theorem publicBatchWrapper86_f19227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 3) = a (.wire 80 79) * a (.virt 15985) := by
  have c70806 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70807 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70808 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1149_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_0
  simp only [← c70806, ← c70807, ← c70808] at e_1149_0
  have hr := e_1149_0
  linear_combination hr

theorem publicBatchWrapper86_f19228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 7) = a (.wire 80 79) * a (.virt 15986) := by
  have c70809 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70810 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70811 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1149_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_1
  simp only [← c70809, ← c70810, ← c70811] at e_1149_1
  have hr := e_1149_1
  linear_combination hr

theorem publicBatchWrapper86_f19229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 11) = a (.wire 80 79) * a (.virt 15987) := by
  have c70812 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70813 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70814 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1149_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_2
  simp only [← c70812, ← c70813, ← c70814] at e_1149_2
  have hr := e_1149_2
  linear_combination hr

theorem publicBatchWrapper86_f19230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 15) = a (.wire 80 79) * a (.virt 15988) := by
  have c70815 := (publicBatchWrapper86_copies2212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70816 := (publicBatchWrapper86_copies2213 a h).1
  have c70817 := (publicBatchWrapper86_copies2213 a h).2.1
  have e_1149_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_3
  simp only [← c70815, ← c70816, ← c70817] at e_1149_3
  have hr := e_1149_3
  linear_combination hr

theorem publicBatchWrapper86_f19231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 19) = a (.wire 80 79) * a (.virt 15989) := by
  have c70818 := (publicBatchWrapper86_copies2213 a h).2.2.1
  have c70819 := (publicBatchWrapper86_copies2213 a h).2.2.2.1
  have c70820 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.1
  have e_1149_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_4
  simp only [← c70818, ← c70819, ← c70820] at e_1149_4
  have hr := e_1149_4
  linear_combination hr

theorem publicBatchWrapper86_f19232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 23) = a (.wire 80 79) * a (.virt 15990) := by
  have c70821 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.1
  have c70822 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.1
  have c70823 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.1
  have e_1149_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_5
  simp only [← c70821, ← c70822, ← c70823] at e_1149_5
  have hr := e_1149_5
  linear_combination hr

theorem publicBatchWrapper86_f19233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 27) = a (.wire 80 79) * a (.virt 15991) := by
  have c70824 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.1
  have c70825 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.1
  have c70826 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1149_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_6
  simp only [← c70824, ← c70825, ← c70826] at e_1149_6
  have hr := e_1149_6
  linear_combination hr

theorem publicBatchWrapper86_f19234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 31) = a (.wire 80 79) * a (.virt 15992) := by
  have c70827 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70828 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70829 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1149_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_7
  simp only [← c70827, ← c70828, ← c70829] at e_1149_7
  have hr := e_1149_7
  linear_combination hr

theorem publicBatchWrapper86_f19235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 35) = a (.wire 80 79) * a (.virt 15993) := by
  have c70830 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70831 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70832 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1149_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_8
  simp only [← c70830, ← c70831, ← c70832] at e_1149_8
  have hr := e_1149_8
  linear_combination hr

theorem publicBatchWrapper86_f19236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 39) = a (.wire 80 79) * a (.virt 15994) := by
  have c70833 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70834 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70835 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1149_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_9
  simp only [← c70833, ← c70834, ← c70835] at e_1149_9
  have hr := e_1149_9
  linear_combination hr

theorem publicBatchWrapper86_f19237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 43) = a (.wire 80 79) * a (.virt 15995) := by
  have c70836 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70837 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70838 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1149_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_10
  simp only [← c70836, ← c70837, ← c70838] at e_1149_10
  have hr := e_1149_10
  linear_combination hr

theorem publicBatchWrapper86_f19238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 47) = a (.wire 80 79) * a (.virt 15996) := by
  have c70839 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70840 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70841 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1149_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_11
  simp only [← c70839, ← c70840, ← c70841] at e_1149_11
  have hr := e_1149_11
  linear_combination hr

theorem publicBatchWrapper86_f19239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 51) = a (.wire 80 79) * a (.virt 15997) := by
  have c70842 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70843 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70844 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1149_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_12
  simp only [← c70842, ← c70843, ← c70844] at e_1149_12
  have hr := e_1149_12
  linear_combination hr

theorem publicBatchWrapper86_f19240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 55) = a (.wire 80 79) * a (.virt 15998) := by
  have c70845 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70846 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70847 := (publicBatchWrapper86_copies2213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1149_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_13
  simp only [← c70845, ← c70846, ← c70847] at e_1149_13
  have hr := e_1149_13
  linear_combination hr

theorem publicBatchWrapper86_f19241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 59) = a (.wire 80 79) * a (.virt 15999) := by
  have c70848 := (publicBatchWrapper86_copies2214 a h).1
  have c70849 := (publicBatchWrapper86_copies2214 a h).2.1
  have c70850 := (publicBatchWrapper86_copies2214 a h).2.2.1
  have e_1149_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_14
  simp only [← c70848, ← c70849, ← c70850] at e_1149_14
  have hr := e_1149_14
  linear_combination hr

theorem publicBatchWrapper86_f19242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 63) = a (.wire 80 79) * a (.virt 16000) := by
  have c70851 := (publicBatchWrapper86_copies2214 a h).2.2.2.1
  have c70852 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.1
  have c70853 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.1
  have e_1149_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_15
  simp only [← c70851, ← c70852, ← c70853] at e_1149_15
  have hr := e_1149_15
  linear_combination hr

theorem publicBatchWrapper86_f19243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 67) = a (.wire 80 79) * a (.virt 16001) := by
  have c70854 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.1
  have c70855 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.1
  have c70856 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.1
  have e_1149_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_16
  simp only [← c70854, ← c70855, ← c70856] at e_1149_16
  have hr := e_1149_16
  linear_combination hr

theorem publicBatchWrapper86_f19244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 71) = a (.wire 82 35) * a (.virt 16170) := by
  have c70857 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.1
  have c70858 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70859 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1149_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_17
  simp only [← c70857, ← c70858, ← c70859] at e_1149_17
  have hr := e_1149_17
  linear_combination hr

theorem publicBatchWrapper86_f19245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 75) = a (.wire 82 35) * a (.virt 16171) := by
  have c70860 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70861 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70862 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1149_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_18
  simp only [← c70860, ← c70861, ← c70862] at e_1149_18
  have hr := e_1149_18
  linear_combination hr

theorem publicBatchWrapper86_f19246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1149 79) = a (.wire 82 35) * a (.virt 16172) := by
  have c70863 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70864 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70865 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1149_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1149_19
  simp only [← c70863, ← c70864, ← c70865] at e_1149_19
  have hr := e_1149_19
  linear_combination hr

theorem publicBatchWrapper86_f19247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 3) = a (.wire 82 35) * a (.virt 16173) := by
  have c70866 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70867 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70868 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1150_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_0
  simp only [← c70866, ← c70867, ← c70868] at e_1150_0
  have hr := e_1150_0
  linear_combination hr

theorem publicBatchWrapper86_f19248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 7) = a (.wire 82 35) * a (.virt 16174) := by
  have c70869 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70870 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70871 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1150_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_1
  simp only [← c70869, ← c70870, ← c70871] at e_1150_1
  have hr := e_1150_1
  linear_combination hr

theorem publicBatchWrapper86_f19249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 11) = a (.wire 82 35) * a (.virt 16175) := by
  have c70872 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70873 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70874 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1150_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_2
  simp only [← c70872, ← c70873, ← c70874] at e_1150_2
  have hr := e_1150_2
  linear_combination hr

theorem publicBatchWrapper86_f19250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 15) = a (.wire 82 35) * a (.virt 16176) := by
  have c70875 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70876 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70877 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1150_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_3
  simp only [← c70875, ← c70876, ← c70877] at e_1150_3
  have hr := e_1150_3
  linear_combination hr

theorem publicBatchWrapper86_f19251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 19) = a (.wire 82 35) * a (.virt 16177) := by
  have c70878 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70879 := (publicBatchWrapper86_copies2214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70880 := (publicBatchWrapper86_copies2215 a h).1
  have e_1150_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_4
  simp only [← c70878, ← c70879, ← c70880] at e_1150_4
  have hr := e_1150_4
  linear_combination hr

theorem publicBatchWrapper86_f19252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 23) = a (.wire 82 35) * a (.virt 16178) := by
  have c70881 := (publicBatchWrapper86_copies2215 a h).2.1
  have c70882 := (publicBatchWrapper86_copies2215 a h).2.2.1
  have c70883 := (publicBatchWrapper86_copies2215 a h).2.2.2.1
  have e_1150_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_5
  simp only [← c70881, ← c70882, ← c70883] at e_1150_5
  have hr := e_1150_5
  linear_combination hr

theorem publicBatchWrapper86_f19253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 27) = a (.wire 82 35) * a (.virt 16179) := by
  have c70884 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.1
  have c70885 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.1
  have c70886 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.1
  have e_1150_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_6
  simp only [← c70884, ← c70885, ← c70886] at e_1150_6
  have hr := e_1150_6
  linear_combination hr

theorem publicBatchWrapper86_f19254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 31) = a (.wire 82 35) * a (.virt 16180) := by
  have c70887 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.1
  have c70888 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.1
  have c70889 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.1
  have e_1150_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_7
  simp only [← c70887, ← c70888, ← c70889] at e_1150_7
  have hr := e_1150_7
  linear_combination hr

theorem publicBatchWrapper86_f19255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 35) = a (.wire 82 35) * a (.virt 16181) := by
  have c70890 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70891 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70892 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1150_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_8
  simp only [← c70890, ← c70891, ← c70892] at e_1150_8
  have hr := e_1150_8
  linear_combination hr

theorem publicBatchWrapper86_f19256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 39) = a (.wire 82 35) * a (.virt 16182) := by
  have c70893 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70894 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70895 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1150_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_9
  simp only [← c70893, ← c70894, ← c70895] at e_1150_9
  have hr := e_1150_9
  linear_combination hr

theorem publicBatchWrapper86_f19257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 43) = a (.wire 82 35) * a (.virt 16183) := by
  have c70896 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70897 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70898 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1150_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_10
  simp only [← c70896, ← c70897, ← c70898] at e_1150_10
  have hr := e_1150_10
  linear_combination hr

theorem publicBatchWrapper86_f19258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 47) = a (.wire 82 35) * a (.virt 16184) := by
  have c70899 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70900 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70901 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1150_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_11
  simp only [← c70899, ← c70900, ← c70901] at e_1150_11
  have hr := e_1150_11
  linear_combination hr

theorem publicBatchWrapper86_f19259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 51) = a (.wire 82 35) * a (.virt 16185) := by
  have c70902 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70903 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70904 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1150_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_12
  simp only [← c70902, ← c70903, ← c70904] at e_1150_12
  have hr := e_1150_12
  linear_combination hr

theorem publicBatchWrapper86_f19260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 55) = a (.wire 82 35) * a (.virt 16186) := by
  have c70905 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70906 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70907 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1150_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_13
  simp only [← c70905, ← c70906, ← c70907] at e_1150_13
  have hr := e_1150_13
  linear_combination hr

theorem publicBatchWrapper86_f19261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 59) = a (.wire 82 35) * a (.virt 16187) := by
  have c70908 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70909 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70910 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1150_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_14
  simp only [← c70908, ← c70909, ← c70910] at e_1150_14
  have hr := e_1150_14
  linear_combination hr

theorem publicBatchWrapper86_f19262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 63) = a (.wire 82 35) * a (.virt 16188) := by
  have c70911 := (publicBatchWrapper86_copies2215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70912 := (publicBatchWrapper86_copies2216 a h).1
  have c70913 := (publicBatchWrapper86_copies2216 a h).2.1
  have e_1150_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_15
  simp only [← c70911, ← c70912, ← c70913] at e_1150_15
  have hr := e_1150_15
  linear_combination hr

theorem publicBatchWrapper86_f19263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 67) = a (.wire 82 35) * a (.virt 16189) := by
  have c70914 := (publicBatchWrapper86_copies2216 a h).2.2.1
  have c70915 := (publicBatchWrapper86_copies2216 a h).2.2.2.1
  have c70916 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.1
  have e_1150_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_16
  simp only [← c70914, ← c70915, ← c70916] at e_1150_16
  have hr := e_1150_16
  linear_combination hr

theorem publicBatchWrapper86_f19264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 71) = a (.wire 82 35) * a (.virt 16190) := by
  have c70917 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.1
  have c70918 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.1
  have c70919 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.1
  have e_1150_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_17
  simp only [← c70917, ← c70918, ← c70919] at e_1150_17
  have hr := e_1150_17
  linear_combination hr

theorem publicBatchWrapper86_f19265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 75) = a (.wire 82 35) * a (.virt 16191) := by
  have c70920 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.1
  have c70921 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.1
  have c70922 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1150_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_18
  simp only [← c70920, ← c70921, ← c70922] at e_1150_18
  have hr := e_1150_18
  linear_combination hr

theorem publicBatchWrapper86_f19266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1150 79) = a (.wire 82 35) * a (.virt 16192) := by
  have c70923 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70924 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70925 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1150_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1150_19
  simp only [← c70923, ← c70924, ← c70925] at e_1150_19
  have hr := e_1150_19
  linear_combination hr

theorem publicBatchWrapper86_f19267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 3) = a (.wire 82 35) * a (.virt 16193) := by
  have c70926 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70927 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70928 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1151_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_0
  simp only [← c70926, ← c70927, ← c70928] at e_1151_0
  have hr := e_1151_0
  linear_combination hr

theorem publicBatchWrapper86_f19268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 7) = a (.wire 82 35) * a (.virt 16194) := by
  have c70929 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70930 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70931 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1151_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_1
  simp only [← c70929, ← c70930, ← c70931] at e_1151_1
  have hr := e_1151_1
  linear_combination hr

theorem publicBatchWrapper86_f19269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 11) = a (.wire 82 35) * a (.virt 16195) := by
  have c70932 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70933 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70934 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1151_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_2
  simp only [← c70932, ← c70933, ← c70934] at e_1151_2
  have hr := e_1151_2
  linear_combination hr

theorem publicBatchWrapper86_f19270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 15) = a (.wire 82 35) * a (.virt 16196) := by
  have c70935 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70936 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70937 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1151_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_3
  simp only [← c70935, ← c70936, ← c70937] at e_1151_3
  have hr := e_1151_3
  linear_combination hr

theorem publicBatchWrapper86_f19271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 19) = a (.wire 82 35) * a (.virt 16197) := by
  have c70938 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70939 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70940 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1151_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_4
  simp only [← c70938, ← c70939, ← c70940] at e_1151_4
  have hr := e_1151_4
  linear_combination hr

theorem publicBatchWrapper86_f19272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 23) = a (.wire 82 35) * a (.virt 16198) := by
  have c70941 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70942 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70943 := (publicBatchWrapper86_copies2216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1151_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_5
  simp only [← c70941, ← c70942, ← c70943] at e_1151_5
  have hr := e_1151_5
  linear_combination hr

theorem publicBatchWrapper86_f19273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 27) = a (.wire 82 35) * a (.virt 16199) := by
  have c70944 := (publicBatchWrapper86_copies2217 a h).1
  have c70945 := (publicBatchWrapper86_copies2217 a h).2.1
  have c70946 := (publicBatchWrapper86_copies2217 a h).2.2.1
  have e_1151_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_6
  simp only [← c70944, ← c70945, ← c70946] at e_1151_6
  have hr := e_1151_6
  linear_combination hr

theorem publicBatchWrapper86_f19274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 31) = a (.wire 82 35) * a (.virt 16200) := by
  have c70947 := (publicBatchWrapper86_copies2217 a h).2.2.2.1
  have c70948 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.1
  have c70949 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.1
  have e_1151_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_7
  simp only [← c70947, ← c70948, ← c70949] at e_1151_7
  have hr := e_1151_7
  linear_combination hr

theorem publicBatchWrapper86_f19275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 35) = a (.wire 82 35) * a (.virt 16201) := by
  have c70950 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.1
  have c70951 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.1
  have c70952 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.1
  have e_1151_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_8
  simp only [← c70950, ← c70951, ← c70952] at e_1151_8
  have hr := e_1151_8
  linear_combination hr

theorem publicBatchWrapper86_f19276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 39) = a (.wire 82 71) * a (.virt 16370) := by
  have c70953 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.1
  have c70954 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70955 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1151_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_9
  simp only [← c70953, ← c70954, ← c70955] at e_1151_9
  have hr := e_1151_9
  linear_combination hr

theorem publicBatchWrapper86_f19277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 43) = a (.wire 82 71) * a (.virt 16371) := by
  have c70956 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70957 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70958 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1151_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_10
  simp only [← c70956, ← c70957, ← c70958] at e_1151_10
  have hr := e_1151_10
  linear_combination hr

theorem publicBatchWrapper86_f19278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 47) = a (.wire 82 71) * a (.virt 16372) := by
  have c70959 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70960 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70961 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1151_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_11
  simp only [← c70959, ← c70960, ← c70961] at e_1151_11
  have hr := e_1151_11
  linear_combination hr

theorem publicBatchWrapper86_f19279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 51) = a (.wire 82 71) * a (.virt 16373) := by
  have c70962 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70963 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70964 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1151_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_12
  simp only [← c70962, ← c70963, ← c70964] at e_1151_12
  have hr := e_1151_12
  linear_combination hr

theorem publicBatchWrapper86_f19280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 55) = a (.wire 82 71) * a (.virt 16374) := by
  have c70965 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70966 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70967 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1151_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_13
  simp only [← c70965, ← c70966, ← c70967] at e_1151_13
  have hr := e_1151_13
  linear_combination hr

theorem publicBatchWrapper86_f19281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 59) = a (.wire 82 71) * a (.virt 16375) := by
  have c70968 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70969 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70970 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1151_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_14
  simp only [← c70968, ← c70969, ← c70970] at e_1151_14
  have hr := e_1151_14
  linear_combination hr

theorem publicBatchWrapper86_f19282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 63) = a (.wire 82 71) * a (.virt 16376) := by
  have c70971 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70972 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70973 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1151_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_15
  simp only [← c70971, ← c70972, ← c70973] at e_1151_15
  have hr := e_1151_15
  linear_combination hr

theorem publicBatchWrapper86_f19283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 67) = a (.wire 82 71) * a (.virt 16377) := by
  have c70974 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70975 := (publicBatchWrapper86_copies2217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c70976 := (publicBatchWrapper86_copies2218 a h).1
  have e_1151_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_16
  simp only [← c70974, ← c70975, ← c70976] at e_1151_16
  have hr := e_1151_16
  linear_combination hr

theorem publicBatchWrapper86_f19284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 71) = a (.wire 82 71) * a (.virt 16378) := by
  have c70977 := (publicBatchWrapper86_copies2218 a h).2.1
  have c70978 := (publicBatchWrapper86_copies2218 a h).2.2.1
  have c70979 := (publicBatchWrapper86_copies2218 a h).2.2.2.1
  have e_1151_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_17
  simp only [← c70977, ← c70978, ← c70979] at e_1151_17
  have hr := e_1151_17
  linear_combination hr

theorem publicBatchWrapper86_f19285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 75) = a (.wire 82 71) * a (.virt 16379) := by
  have c70980 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.1
  have c70981 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.1
  have c70982 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.1
  have e_1151_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_18
  simp only [← c70980, ← c70981, ← c70982] at e_1151_18
  have hr := e_1151_18
  linear_combination hr

theorem publicBatchWrapper86_f19286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1151 79) = a (.wire 82 71) * a (.virt 16380) := by
  have c70983 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.1
  have c70984 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.1
  have c70985 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.1
  have e_1151_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1151_19
  simp only [← c70983, ← c70984, ← c70985] at e_1151_19
  have hr := e_1151_19
  linear_combination hr

theorem publicBatchWrapper86_f19287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 3) = a (.wire 82 71) * a (.virt 16381) := by
  have c70986 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.1
  have c70987 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c70988 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1152_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_0
  simp only [← c70986, ← c70987, ← c70988] at e_1152_0
  have hr := e_1152_0
  linear_combination hr

theorem publicBatchWrapper86_f19288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 7) = a (.wire 82 71) * a (.virt 16382) := by
  have c70989 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70990 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70991 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1152_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_1
  simp only [← c70989, ← c70990, ← c70991] at e_1152_1
  have hr := e_1152_1
  linear_combination hr

theorem publicBatchWrapper86_f19289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 11) = a (.wire 82 71) * a (.virt 16383) := by
  have c70992 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70993 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70994 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1152_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_2
  simp only [← c70992, ← c70993, ← c70994] at e_1152_2
  have hr := e_1152_2
  linear_combination hr

theorem publicBatchWrapper86_f19290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 15) = a (.wire 82 71) * a (.virt 16384) := by
  have c70995 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70996 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70997 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1152_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_3
  simp only [← c70995, ← c70996, ← c70997] at e_1152_3
  have hr := e_1152_3
  linear_combination hr

theorem publicBatchWrapper86_f19291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 19) = a (.wire 82 71) * a (.virt 16385) := by
  have c70998 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c70999 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71000 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1152_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_4
  simp only [← c70998, ← c70999, ← c71000] at e_1152_4
  have hr := e_1152_4
  linear_combination hr

theorem publicBatchWrapper86_f19292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 23) = a (.wire 82 71) * a (.virt 16386) := by
  have c71001 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71002 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71003 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1152_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_5
  simp only [← c71001, ← c71002, ← c71003] at e_1152_5
  have hr := e_1152_5
  linear_combination hr

theorem publicBatchWrapper86_f19293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 27) = a (.wire 82 71) * a (.virt 16387) := by
  have c71004 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71005 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71006 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1152_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_6
  simp only [← c71004, ← c71005, ← c71006] at e_1152_6
  have hr := e_1152_6
  linear_combination hr

theorem publicBatchWrapper86_f19294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 31) = a (.wire 82 71) * a (.virt 16388) := by
  have c71007 := (publicBatchWrapper86_copies2218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c71008 := (publicBatchWrapper86_copies2219 a h).1
  have c71009 := (publicBatchWrapper86_copies2219 a h).2.1
  have e_1152_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_7
  simp only [← c71007, ← c71008, ← c71009] at e_1152_7
  have hr := e_1152_7
  linear_combination hr

theorem publicBatchWrapper86_f19295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 35) = a (.wire 82 71) * a (.virt 16389) := by
  have c71010 := (publicBatchWrapper86_copies2219 a h).2.2.1
  have c71011 := (publicBatchWrapper86_copies2219 a h).2.2.2.1
  have c71012 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.1
  have e_1152_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_8
  simp only [← c71010, ← c71011, ← c71012] at e_1152_8
  have hr := e_1152_8
  linear_combination hr

theorem publicBatchWrapper86_f19296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 39) = a (.wire 82 71) * a (.virt 16390) := by
  have c71013 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.1
  have c71014 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.1
  have c71015 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.1
  have e_1152_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_9
  simp only [← c71013, ← c71014, ← c71015] at e_1152_9
  have hr := e_1152_9
  linear_combination hr

theorem publicBatchWrapper86_f19297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 43) = a (.wire 82 71) * a (.virt 16391) := by
  have c71016 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.1
  have c71017 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.1
  have c71018 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1152_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_10
  simp only [← c71016, ← c71017, ← c71018] at e_1152_10
  have hr := e_1152_10
  linear_combination hr

theorem publicBatchWrapper86_f19298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 47) = a (.wire 82 71) * a (.virt 16392) := by
  have c71019 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c71020 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71021 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1152_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_11
  simp only [← c71019, ← c71020, ← c71021] at e_1152_11
  have hr := e_1152_11
  linear_combination hr

theorem publicBatchWrapper86_f19299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 51) = a (.wire 82 71) * a (.virt 16393) := by
  have c71022 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71023 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71024 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1152_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_12
  simp only [← c71022, ← c71023, ← c71024] at e_1152_12
  have hr := e_1152_12
  linear_combination hr

theorem publicBatchWrapper86_f19300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 55) = a (.wire 82 71) * a (.virt 16394) := by
  have c71025 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71026 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71027 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1152_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_13
  simp only [← c71025, ← c71026, ← c71027] at e_1152_13
  have hr := e_1152_13
  linear_combination hr

theorem publicBatchWrapper86_f19301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 59) = a (.wire 82 71) * a (.virt 16395) := by
  have c71028 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71029 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71030 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1152_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_14
  simp only [← c71028, ← c71029, ← c71030] at e_1152_14
  have hr := e_1152_14
  linear_combination hr

theorem publicBatchWrapper86_f19302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 63) = a (.wire 82 71) * a (.virt 16396) := by
  have c71031 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71032 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71033 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1152_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_15
  simp only [← c71031, ← c71032, ← c71033] at e_1152_15
  have hr := e_1152_15
  linear_combination hr

theorem publicBatchWrapper86_f19303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 67) = a (.wire 82 71) * a (.virt 16397) := by
  have c71034 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71035 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71036 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1152_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_16
  simp only [← c71034, ← c71035, ← c71036] at e_1152_16
  have hr := e_1152_16
  linear_combination hr

theorem publicBatchWrapper86_f19304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 71) = a (.wire 82 71) * a (.virt 16398) := by
  have c71037 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71038 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71039 := (publicBatchWrapper86_copies2219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1152_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_17
  simp only [← c71037, ← c71038, ← c71039] at e_1152_17
  have hr := e_1152_17
  linear_combination hr

theorem publicBatchWrapper86_f19305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 75) = a (.wire 82 71) * a (.virt 16399) := by
  have c71040 := (publicBatchWrapper86_copies2220 a h).1
  have c71041 := (publicBatchWrapper86_copies2220 a h).2.1
  have c71042 := (publicBatchWrapper86_copies2220 a h).2.2.1
  have e_1152_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_18
  simp only [← c71040, ← c71041, ← c71042] at e_1152_18
  have hr := e_1152_18
  linear_combination hr

theorem publicBatchWrapper86_f19306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1152 79) = a (.wire 82 71) * a (.virt 16400) := by
  have c71043 := (publicBatchWrapper86_copies2220 a h).2.2.2.1
  have c71044 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.1
  have c71045 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.1
  have e_1152_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1152_19
  simp only [← c71043, ← c71044, ← c71045] at e_1152_19
  have hr := e_1152_19
  linear_combination hr

theorem publicBatchWrapper86_f19307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 3) = a (.wire 82 71) * a (.virt 16401) := by
  have c71046 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.1
  have c71047 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.1
  have c71048 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.1
  have e_1153_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_0
  simp only [← c71046, ← c71047, ← c71048] at e_1153_0
  have hr := e_1153_0
  linear_combination hr

theorem publicBatchWrapper86_f19308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 7) = a (.wire 84 27) * a (.virt 16570) := by
  have c71049 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.1
  have c71050 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.1
  have c71051 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1153_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_1
  simp only [← c71049, ← c71050, ← c71051] at e_1153_1
  have hr := e_1153_1
  linear_combination hr

theorem publicBatchWrapper86_f19309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 11) = a (.wire 84 27) * a (.virt 16571) := by
  have c71052 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71053 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71054 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1153_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_2
  simp only [← c71052, ← c71053, ← c71054] at e_1153_2
  have hr := e_1153_2
  linear_combination hr

theorem publicBatchWrapper86_f19310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 15) = a (.wire 84 27) * a (.virt 16572) := by
  have c71055 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71056 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71057 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1153_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_3
  simp only [← c71055, ← c71056, ← c71057] at e_1153_3
  have hr := e_1153_3
  linear_combination hr

theorem publicBatchWrapper86_f19311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 19) = a (.wire 84 27) * a (.virt 16573) := by
  have c71058 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71059 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71060 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1153_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_4
  simp only [← c71058, ← c71059, ← c71060] at e_1153_4
  have hr := e_1153_4
  linear_combination hr

theorem publicBatchWrapper86_f19312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 23) = a (.wire 84 27) * a (.virt 16574) := by
  have c71061 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71062 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71063 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1153_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_5
  simp only [← c71061, ← c71062, ← c71063] at e_1153_5
  have hr := e_1153_5
  linear_combination hr

theorem publicBatchWrapper86_f19313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 27) = a (.wire 84 27) * a (.virt 16575) := by
  have c71064 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71065 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71066 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1153_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_6
  simp only [← c71064, ← c71065, ← c71066] at e_1153_6
  have hr := e_1153_6
  linear_combination hr

theorem publicBatchWrapper86_f19314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 31) = a (.wire 84 27) * a (.virt 16576) := by
  have c71067 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71068 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71069 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1153_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_7
  simp only [← c71067, ← c71068, ← c71069] at e_1153_7
  have hr := e_1153_7
  linear_combination hr

theorem publicBatchWrapper86_f19315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 35) = a (.wire 84 27) * a (.virt 16577) := by
  have c71070 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71071 := (publicBatchWrapper86_copies2220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c71072 := (publicBatchWrapper86_copies2221 a h).1
  have e_1153_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_8
  simp only [← c71070, ← c71071, ← c71072] at e_1153_8
  have hr := e_1153_8
  linear_combination hr

theorem publicBatchWrapper86_f19316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 39) = a (.wire 84 27) * a (.virt 16578) := by
  have c71073 := (publicBatchWrapper86_copies2221 a h).2.1
  have c71074 := (publicBatchWrapper86_copies2221 a h).2.2.1
  have c71075 := (publicBatchWrapper86_copies2221 a h).2.2.2.1
  have e_1153_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_9
  simp only [← c71073, ← c71074, ← c71075] at e_1153_9
  have hr := e_1153_9
  linear_combination hr

theorem publicBatchWrapper86_f19317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 43) = a (.wire 84 27) * a (.virt 16579) := by
  have c71076 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.1
  have c71077 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.1
  have c71078 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.1
  have e_1153_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_10
  simp only [← c71076, ← c71077, ← c71078] at e_1153_10
  have hr := e_1153_10
  linear_combination hr

theorem publicBatchWrapper86_f19318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 47) = a (.wire 84 27) * a (.virt 16580) := by
  have c71079 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.1
  have c71080 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.1
  have c71081 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.1
  have e_1153_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_11
  simp only [← c71079, ← c71080, ← c71081] at e_1153_11
  have hr := e_1153_11
  linear_combination hr

theorem publicBatchWrapper86_f19319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 51) = a (.wire 84 27) * a (.virt 16581) := by
  have c71082 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.1
  have c71083 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c71084 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1153_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_12
  simp only [← c71082, ← c71083, ← c71084] at e_1153_12
  have hr := e_1153_12
  linear_combination hr

theorem publicBatchWrapper86_f19320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 55) = a (.wire 84 27) * a (.virt 16582) := by
  have c71085 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71086 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71087 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1153_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_13
  simp only [← c71085, ← c71086, ← c71087] at e_1153_13
  have hr := e_1153_13
  linear_combination hr

theorem publicBatchWrapper86_f19321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 59) = a (.wire 84 27) * a (.virt 16583) := by
  have c71088 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71089 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71090 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1153_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_14
  simp only [← c71088, ← c71089, ← c71090] at e_1153_14
  have hr := e_1153_14
  linear_combination hr

theorem publicBatchWrapper86_f19322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 63) = a (.wire 84 27) * a (.virt 16584) := by
  have c71091 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71092 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71093 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1153_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_15
  simp only [← c71091, ← c71092, ← c71093] at e_1153_15
  have hr := e_1153_15
  linear_combination hr

theorem publicBatchWrapper86_f19323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 67) = a (.wire 84 27) * a (.virt 16585) := by
  have c71094 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71095 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71096 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1153_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_16
  simp only [← c71094, ← c71095, ← c71096] at e_1153_16
  have hr := e_1153_16
  linear_combination hr

theorem publicBatchWrapper86_f19324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 71) = a (.wire 84 27) * a (.virt 16586) := by
  have c71097 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71098 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71099 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1153_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_17
  simp only [← c71097, ← c71098, ← c71099] at e_1153_17
  have hr := e_1153_17
  linear_combination hr

theorem publicBatchWrapper86_f19325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 75) = a (.wire 84 27) * a (.virt 16587) := by
  have c71100 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71101 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71102 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1153_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_18
  simp only [← c71100, ← c71101, ← c71102] at e_1153_18
  have hr := e_1153_18
  linear_combination hr

theorem publicBatchWrapper86_f19326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1153 79) = a (.wire 84 27) * a (.virt 16588) := by
  have c71103 := (publicBatchWrapper86_copies2221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c71104 := (publicBatchWrapper86_copies2222 a h).1
  have c71105 := (publicBatchWrapper86_copies2222 a h).2.1
  have e_1153_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1153_19
  simp only [← c71103, ← c71104, ← c71105] at e_1153_19
  have hr := e_1153_19
  linear_combination hr

theorem publicBatchWrapper86_f19327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 3) = a (.wire 84 27) * a (.virt 16589) := by
  have c71106 := (publicBatchWrapper86_copies2222 a h).2.2.1
  have c71107 := (publicBatchWrapper86_copies2222 a h).2.2.2.1
  have c71108 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.1
  have e_1154_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_0
  simp only [← c71106, ← c71107, ← c71108] at e_1154_0
  have hr := e_1154_0
  linear_combination hr

theorem publicBatchWrapper86_f19328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 7) = a (.wire 84 27) * a (.virt 16590) := by
  have c71109 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.1
  have c71110 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.1
  have c71111 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.1
  have e_1154_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_1
  simp only [← c71109, ← c71110, ← c71111] at e_1154_1
  have hr := e_1154_1
  linear_combination hr

theorem publicBatchWrapper86_f19329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 11) = a (.wire 84 27) * a (.virt 16591) := by
  have c71112 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.1
  have c71113 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.1
  have c71114 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1154_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_2
  simp only [← c71112, ← c71113, ← c71114] at e_1154_2
  have hr := e_1154_2
  linear_combination hr

theorem publicBatchWrapper86_f19330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 15) = a (.wire 84 27) * a (.virt 16592) := by
  have c71115 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c71116 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71117 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1154_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_3
  simp only [← c71115, ← c71116, ← c71117] at e_1154_3
  have hr := e_1154_3
  linear_combination hr

theorem publicBatchWrapper86_f19331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 19) = a (.wire 84 27) * a (.virt 16593) := by
  have c71118 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71119 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71120 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1154_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_4
  simp only [← c71118, ← c71119, ← c71120] at e_1154_4
  have hr := e_1154_4
  linear_combination hr

theorem publicBatchWrapper86_f19332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 23) = a (.wire 84 27) * a (.virt 16594) := by
  have c71121 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71122 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71123 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1154_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_5
  simp only [← c71121, ← c71122, ← c71123] at e_1154_5
  have hr := e_1154_5
  linear_combination hr

theorem publicBatchWrapper86_f19333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 27) = a (.wire 84 27) * a (.virt 16595) := by
  have c71124 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71125 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71126 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1154_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_6
  simp only [← c71124, ← c71125, ← c71126] at e_1154_6
  have hr := e_1154_6
  linear_combination hr

theorem publicBatchWrapper86_f19334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 31) = a (.wire 84 27) * a (.virt 16596) := by
  have c71127 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71128 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71129 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1154_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_7
  simp only [← c71127, ← c71128, ← c71129] at e_1154_7
  have hr := e_1154_7
  linear_combination hr

theorem publicBatchWrapper86_f19335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 35) = a (.wire 84 27) * a (.virt 16597) := by
  have c71130 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71131 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71132 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1154_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_8
  simp only [← c71130, ← c71131, ← c71132] at e_1154_8
  have hr := e_1154_8
  linear_combination hr

theorem publicBatchWrapper86_f19336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 39) = a (.wire 84 27) * a (.virt 16598) := by
  have c71133 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71134 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71135 := (publicBatchWrapper86_copies2222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1154_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_9
  simp only [← c71133, ← c71134, ← c71135] at e_1154_9
  have hr := e_1154_9
  linear_combination hr

theorem publicBatchWrapper86_f19337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 43) = a (.wire 84 27) * a (.virt 16599) := by
  have c71136 := (publicBatchWrapper86_copies2223 a h).1
  have c71137 := (publicBatchWrapper86_copies2223 a h).2.1
  have c71138 := (publicBatchWrapper86_copies2223 a h).2.2.1
  have e_1154_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_10
  simp only [← c71136, ← c71137, ← c71138] at e_1154_10
  have hr := e_1154_10
  linear_combination hr

theorem publicBatchWrapper86_f19338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 47) = a (.wire 84 27) * a (.virt 16600) := by
  have c71139 := (publicBatchWrapper86_copies2223 a h).2.2.2.1
  have c71140 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.1
  have c71141 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.1
  have e_1154_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_11
  simp only [← c71139, ← c71140, ← c71141] at e_1154_11
  have hr := e_1154_11
  linear_combination hr

theorem publicBatchWrapper86_f19339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 51) = a (.wire 84 27) * a (.virt 16601) := by
  have c71142 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.1
  have c71143 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.1
  have c71144 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.1
  have e_1154_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_12
  simp only [← c71142, ← c71143, ← c71144] at e_1154_12
  have hr := e_1154_12
  linear_combination hr

theorem publicBatchWrapper86_f19340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 55) = a (.wire 84 63) * a (.virt 16770) := by
  have c71145 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.1
  have c71146 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.1
  have c71147 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1154_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_13
  simp only [← c71145, ← c71146, ← c71147] at e_1154_13
  have hr := e_1154_13
  linear_combination hr

theorem publicBatchWrapper86_f19341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 59) = a (.wire 84 63) * a (.virt 16771) := by
  have c71148 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71149 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71150 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1154_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_14
  simp only [← c71148, ← c71149, ← c71150] at e_1154_14
  have hr := e_1154_14
  linear_combination hr

theorem publicBatchWrapper86_f19342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 63) = a (.wire 84 63) * a (.virt 16772) := by
  have c71151 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71152 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71153 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1154_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_15
  simp only [← c71151, ← c71152, ← c71153] at e_1154_15
  have hr := e_1154_15
  linear_combination hr

theorem publicBatchWrapper86_f19343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 67) = a (.wire 84 63) * a (.virt 16773) := by
  have c71154 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71155 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71156 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1154_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_16
  simp only [← c71154, ← c71155, ← c71156] at e_1154_16
  have hr := e_1154_16
  linear_combination hr

theorem publicBatchWrapper86_f19344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 71) = a (.wire 84 63) * a (.virt 16774) := by
  have c71157 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71158 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71159 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1154_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_17
  simp only [← c71157, ← c71158, ← c71159] at e_1154_17
  have hr := e_1154_17
  linear_combination hr

theorem publicBatchWrapper86_f19345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 75) = a (.wire 84 63) * a (.virt 16775) := by
  have c71160 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71161 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71162 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1154_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_18
  simp only [← c71160, ← c71161, ← c71162] at e_1154_18
  have hr := e_1154_18
  linear_combination hr

theorem publicBatchWrapper86_f19346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1154 79) = a (.wire 84 63) * a (.virt 16776) := by
  have c71163 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71164 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71165 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1154_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1154 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1154_19
  simp only [← c71163, ← c71164, ← c71165] at e_1154_19
  have hr := e_1154_19
  linear_combination hr

theorem publicBatchWrapper86_f19347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 3) = a (.wire 84 63) * a (.virt 16777) := by
  have c71166 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71167 := (publicBatchWrapper86_copies2223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c71168 := (publicBatchWrapper86_copies2224 a h).1
  have e_1155_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_0
  simp only [← c71166, ← c71167, ← c71168] at e_1155_0
  have hr := e_1155_0
  linear_combination hr

theorem publicBatchWrapper86_f19348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 7) = a (.wire 84 63) * a (.virt 16778) := by
  have c71169 := (publicBatchWrapper86_copies2224 a h).2.1
  have c71170 := (publicBatchWrapper86_copies2224 a h).2.2.1
  have c71171 := (publicBatchWrapper86_copies2224 a h).2.2.2.1
  have e_1155_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_1
  simp only [← c71169, ← c71170, ← c71171] at e_1155_1
  have hr := e_1155_1
  linear_combination hr

theorem publicBatchWrapper86_f19349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 11) = a (.wire 84 63) * a (.virt 16779) := by
  have c71172 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.1
  have c71173 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.1
  have c71174 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.1
  have e_1155_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_2
  simp only [← c71172, ← c71173, ← c71174] at e_1155_2
  have hr := e_1155_2
  linear_combination hr

theorem publicBatchWrapper86_f19350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 15) = a (.wire 84 63) * a (.virt 16780) := by
  have c71175 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.1
  have c71176 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.1
  have c71177 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.1
  have e_1155_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_3
  simp only [← c71175, ← c71176, ← c71177] at e_1155_3
  have hr := e_1155_3
  linear_combination hr

theorem publicBatchWrapper86_f19351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 19) = a (.wire 84 63) * a (.virt 16781) := by
  have c71178 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.1
  have c71179 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c71180 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1155_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_4
  simp only [← c71178, ← c71179, ← c71180] at e_1155_4
  have hr := e_1155_4
  linear_combination hr

theorem publicBatchWrapper86_f19352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 23) = a (.wire 84 63) * a (.virt 16782) := by
  have c71181 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71182 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71183 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1155_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_5
  simp only [← c71181, ← c71182, ← c71183] at e_1155_5
  have hr := e_1155_5
  linear_combination hr

theorem publicBatchWrapper86_f19353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 27) = a (.wire 84 63) * a (.virt 16783) := by
  have c71184 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71185 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71186 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1155_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_6
  simp only [← c71184, ← c71185, ← c71186] at e_1155_6
  have hr := e_1155_6
  linear_combination hr

theorem publicBatchWrapper86_f19354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 31) = a (.wire 84 63) * a (.virt 16784) := by
  have c71187 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71188 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71189 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1155_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_7
  simp only [← c71187, ← c71188, ← c71189] at e_1155_7
  have hr := e_1155_7
  linear_combination hr

theorem publicBatchWrapper86_f19355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 35) = a (.wire 84 63) * a (.virt 16785) := by
  have c71190 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71191 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71192 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1155_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_8
  simp only [← c71190, ← c71191, ← c71192] at e_1155_8
  have hr := e_1155_8
  linear_combination hr

theorem publicBatchWrapper86_f19356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 39) = a (.wire 84 63) * a (.virt 16786) := by
  have c71193 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71194 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71195 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1155_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_9
  simp only [← c71193, ← c71194, ← c71195] at e_1155_9
  have hr := e_1155_9
  linear_combination hr

theorem publicBatchWrapper86_f19357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 43) = a (.wire 84 63) * a (.virt 16787) := by
  have c71196 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71197 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71198 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1155_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_10
  simp only [← c71196, ← c71197, ← c71198] at e_1155_10
  have hr := e_1155_10
  linear_combination hr

theorem publicBatchWrapper86_f19358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 47) = a (.wire 84 63) * a (.virt 16788) := by
  have c71199 := (publicBatchWrapper86_copies2224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c71200 := (publicBatchWrapper86_copies2225 a h).1
  have c71201 := (publicBatchWrapper86_copies2225 a h).2.1
  have e_1155_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_11
  simp only [← c71199, ← c71200, ← c71201] at e_1155_11
  have hr := e_1155_11
  linear_combination hr

theorem publicBatchWrapper86_f19359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 51) = a (.wire 84 63) * a (.virt 16789) := by
  have c71202 := (publicBatchWrapper86_copies2225 a h).2.2.1
  have c71203 := (publicBatchWrapper86_copies2225 a h).2.2.2.1
  have c71204 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.1
  have e_1155_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_12
  simp only [← c71202, ← c71203, ← c71204] at e_1155_12
  have hr := e_1155_12
  linear_combination hr

theorem publicBatchWrapper86_f19360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 55) = a (.wire 84 63) * a (.virt 16790) := by
  have c71205 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.1
  have c71206 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.1
  have c71207 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.1
  have e_1155_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_13
  simp only [← c71205, ← c71206, ← c71207] at e_1155_13
  have hr := e_1155_13
  linear_combination hr

theorem publicBatchWrapper86_f19361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 59) = a (.wire 84 63) * a (.virt 16791) := by
  have c71208 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.1
  have c71209 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.1
  have c71210 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1155_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_14
  simp only [← c71208, ← c71209, ← c71210] at e_1155_14
  have hr := e_1155_14
  linear_combination hr

theorem publicBatchWrapper86_f19362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 63) = a (.wire 84 63) * a (.virt 16792) := by
  have c71211 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c71212 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71213 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1155_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_15
  simp only [← c71211, ← c71212, ← c71213] at e_1155_15
  have hr := e_1155_15
  linear_combination hr

theorem publicBatchWrapper86_f19363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 67) = a (.wire 84 63) * a (.virt 16793) := by
  have c71214 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71215 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71216 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1155_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_16
  simp only [← c71214, ← c71215, ← c71216] at e_1155_16
  have hr := e_1155_16
  linear_combination hr

theorem publicBatchWrapper86_f19364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 71) = a (.wire 84 63) * a (.virt 16794) := by
  have c71217 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71218 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71219 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1155_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_17
  simp only [← c71217, ← c71218, ← c71219] at e_1155_17
  have hr := e_1155_17
  linear_combination hr

theorem publicBatchWrapper86_f19365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 75) = a (.wire 84 63) * a (.virt 16795) := by
  have c71220 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71221 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71222 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1155_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_18
  simp only [← c71220, ← c71221, ← c71222] at e_1155_18
  have hr := e_1155_18
  linear_combination hr

theorem publicBatchWrapper86_f19366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1155 79) = a (.wire 84 63) * a (.virt 16796) := by
  have c71223 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71224 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71225 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1155_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1155 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1155_19
  simp only [← c71223, ← c71224, ← c71225] at e_1155_19
  have hr := e_1155_19
  linear_combination hr

theorem publicBatchWrapper86_f19367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 3) = a (.wire 84 63) * a (.virt 16797) := by
  have c71226 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71227 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71228 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1156_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_0
  simp only [← c71226, ← c71227, ← c71228] at e_1156_0
  have hr := e_1156_0
  linear_combination hr

theorem publicBatchWrapper86_f19368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 7) = a (.wire 84 63) * a (.virt 16798) := by
  have c71229 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71230 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71231 := (publicBatchWrapper86_copies2225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1156_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_1
  simp only [← c71229, ← c71230, ← c71231] at e_1156_1
  have hr := e_1156_1
  linear_combination hr

theorem publicBatchWrapper86_f19369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 11) = a (.wire 84 63) * a (.virt 16799) := by
  have c71232 := (publicBatchWrapper86_copies2226 a h).1
  have c71233 := (publicBatchWrapper86_copies2226 a h).2.1
  have c71234 := (publicBatchWrapper86_copies2226 a h).2.2.1
  have e_1156_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_2
  simp only [← c71232, ← c71233, ← c71234] at e_1156_2
  have hr := e_1156_2
  linear_combination hr

theorem publicBatchWrapper86_f19370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 15) = a (.wire 84 63) * a (.virt 16800) := by
  have c71235 := (publicBatchWrapper86_copies2226 a h).2.2.2.1
  have c71236 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.1
  have c71237 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.1
  have e_1156_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_3
  simp only [← c71235, ← c71236, ← c71237] at e_1156_3
  have hr := e_1156_3
  linear_combination hr

theorem publicBatchWrapper86_f19371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 19) = a (.wire 84 63) * a (.virt 16801) := by
  have c71238 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.1
  have c71239 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.1
  have c71240 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.1
  have e_1156_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_4
  simp only [← c71238, ← c71239, ← c71240] at e_1156_4
  have hr := e_1156_4
  linear_combination hr

theorem publicBatchWrapper86_f19372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 23) = a (.wire 87 19) * a (.virt 16970) := by
  have c71241 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.1
  have c71242 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.1
  have c71243 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1156_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_5
  simp only [← c71241, ← c71242, ← c71243] at e_1156_5
  have hr := e_1156_5
  linear_combination hr

theorem publicBatchWrapper86_f19373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 27) = a (.wire 87 19) * a (.virt 16971) := by
  have c71244 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71245 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71246 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1156_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_6
  simp only [← c71244, ← c71245, ← c71246] at e_1156_6
  have hr := e_1156_6
  linear_combination hr

theorem publicBatchWrapper86_f19374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 31) = a (.wire 87 19) * a (.virt 16972) := by
  have c71247 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71248 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71249 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1156_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_7
  simp only [← c71247, ← c71248, ← c71249] at e_1156_7
  have hr := e_1156_7
  linear_combination hr

theorem publicBatchWrapper86_f19375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 35) = a (.wire 87 19) * a (.virt 16973) := by
  have c71250 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71251 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71252 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1156_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_8
  simp only [← c71250, ← c71251, ← c71252] at e_1156_8
  have hr := e_1156_8
  linear_combination hr

theorem publicBatchWrapper86_f19376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 39) = a (.wire 87 19) * a (.virt 16974) := by
  have c71253 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71254 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71255 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1156_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_9
  simp only [← c71253, ← c71254, ← c71255] at e_1156_9
  have hr := e_1156_9
  linear_combination hr

theorem publicBatchWrapper86_f19377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 43) = a (.wire 87 19) * a (.virt 16975) := by
  have c71256 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71257 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71258 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1156_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_10
  simp only [← c71256, ← c71257, ← c71258] at e_1156_10
  have hr := e_1156_10
  linear_combination hr

theorem publicBatchWrapper86_f19378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 47) = a (.wire 87 19) * a (.virt 16976) := by
  have c71259 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71260 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71261 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1156_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_11
  simp only [← c71259, ← c71260, ← c71261] at e_1156_11
  have hr := e_1156_11
  linear_combination hr

theorem publicBatchWrapper86_f19379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 51) = a (.wire 87 19) * a (.virt 16977) := by
  have c71262 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71263 := (publicBatchWrapper86_copies2226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c71264 := (publicBatchWrapper86_copies2227 a h).1
  have e_1156_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_12
  simp only [← c71262, ← c71263, ← c71264] at e_1156_12
  have hr := e_1156_12
  linear_combination hr

theorem publicBatchWrapper86_f19380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 55) = a (.wire 87 19) * a (.virt 16978) := by
  have c71265 := (publicBatchWrapper86_copies2227 a h).2.1
  have c71266 := (publicBatchWrapper86_copies2227 a h).2.2.1
  have c71267 := (publicBatchWrapper86_copies2227 a h).2.2.2.1
  have e_1156_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_13
  simp only [← c71265, ← c71266, ← c71267] at e_1156_13
  have hr := e_1156_13
  linear_combination hr

theorem publicBatchWrapper86_f19381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 59) = a (.wire 87 19) * a (.virt 16979) := by
  have c71268 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.1
  have c71269 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.1
  have c71270 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.1
  have e_1156_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_14
  simp only [← c71268, ← c71269, ← c71270] at e_1156_14
  have hr := e_1156_14
  linear_combination hr

theorem publicBatchWrapper86_f19382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 63) = a (.wire 87 19) * a (.virt 16980) := by
  have c71271 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.1
  have c71272 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.1
  have c71273 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.1
  have e_1156_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_15
  simp only [← c71271, ← c71272, ← c71273] at e_1156_15
  have hr := e_1156_15
  linear_combination hr

theorem publicBatchWrapper86_f19383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 67) = a (.wire 87 19) * a (.virt 16981) := by
  have c71274 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.1
  have c71275 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c71276 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1156_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_16
  simp only [← c71274, ← c71275, ← c71276] at e_1156_16
  have hr := e_1156_16
  linear_combination hr

theorem publicBatchWrapper86_f19384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 71) = a (.wire 87 19) * a (.virt 16982) := by
  have c71277 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71278 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71279 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1156_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_17
  simp only [← c71277, ← c71278, ← c71279] at e_1156_17
  have hr := e_1156_17
  linear_combination hr

theorem publicBatchWrapper86_f19385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 75) = a (.wire 87 19) * a (.virt 16983) := by
  have c71280 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71281 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71282 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1156_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_18
  simp only [← c71280, ← c71281, ← c71282] at e_1156_18
  have hr := e_1156_18
  linear_combination hr

theorem publicBatchWrapper86_f19386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1156 79) = a (.wire 87 19) * a (.virt 16984) := by
  have c71283 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71284 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71285 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1156_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1156 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1156_19
  simp only [← c71283, ← c71284, ← c71285] at e_1156_19
  have hr := e_1156_19
  linear_combination hr

theorem publicBatchWrapper86_f19387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 3) = a (.wire 87 19) * a (.virt 16985) := by
  have c71286 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71287 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71288 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1157_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_0
  simp only [← c71286, ← c71287, ← c71288] at e_1157_0
  have hr := e_1157_0
  linear_combination hr

theorem publicBatchWrapper86_f19388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 7) = a (.wire 87 19) * a (.virt 16986) := by
  have c71289 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71290 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71291 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1157_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_1
  simp only [← c71289, ← c71290, ← c71291] at e_1157_1
  have hr := e_1157_1
  linear_combination hr

theorem publicBatchWrapper86_f19389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 11) = a (.wire 87 19) * a (.virt 16987) := by
  have c71292 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71293 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71294 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1157_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_2
  simp only [← c71292, ← c71293, ← c71294] at e_1157_2
  have hr := e_1157_2
  linear_combination hr

theorem publicBatchWrapper86_f19390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 15) = a (.wire 87 19) * a (.virt 16988) := by
  have c71295 := (publicBatchWrapper86_copies2227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c71296 := (publicBatchWrapper86_copies2228 a h).1
  have c71297 := (publicBatchWrapper86_copies2228 a h).2.1
  have e_1157_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_3
  simp only [← c71295, ← c71296, ← c71297] at e_1157_3
  have hr := e_1157_3
  linear_combination hr

theorem publicBatchWrapper86_f19391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 19) = a (.wire 87 19) * a (.virt 16989) := by
  have c71298 := (publicBatchWrapper86_copies2228 a h).2.2.1
  have c71299 := (publicBatchWrapper86_copies2228 a h).2.2.2.1
  have c71300 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.1
  have e_1157_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_4
  simp only [← c71298, ← c71299, ← c71300] at e_1157_4
  have hr := e_1157_4
  linear_combination hr

theorem publicBatchWrapper86_f19392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 23) = a (.wire 87 19) * a (.virt 16990) := by
  have c71301 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.1
  have c71302 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.1
  have c71303 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.1
  have e_1157_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_5
  simp only [← c71301, ← c71302, ← c71303] at e_1157_5
  have hr := e_1157_5
  linear_combination hr

theorem publicBatchWrapper86_f19393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 27) = a (.wire 87 19) * a (.virt 16991) := by
  have c71304 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.1
  have c71305 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.1
  have c71306 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1157_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_6
  simp only [← c71304, ← c71305, ← c71306] at e_1157_6
  have hr := e_1157_6
  linear_combination hr

theorem publicBatchWrapper86_f19394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 31) = a (.wire 87 19) * a (.virt 16992) := by
  have c71307 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c71308 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71309 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1157_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_7
  simp only [← c71307, ← c71308, ← c71309] at e_1157_7
  have hr := e_1157_7
  linear_combination hr

theorem publicBatchWrapper86_f19395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 35) = a (.wire 87 19) * a (.virt 16993) := by
  have c71310 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71311 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71312 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1157_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_8
  simp only [← c71310, ← c71311, ← c71312] at e_1157_8
  have hr := e_1157_8
  linear_combination hr

theorem publicBatchWrapper86_f19396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 39) = a (.wire 87 19) * a (.virt 16994) := by
  have c71313 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71314 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71315 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1157_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_9
  simp only [← c71313, ← c71314, ← c71315] at e_1157_9
  have hr := e_1157_9
  linear_combination hr

theorem publicBatchWrapper86_f19397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 43) = a (.wire 87 19) * a (.virt 16995) := by
  have c71316 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71317 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71318 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1157_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_10
  simp only [← c71316, ← c71317, ← c71318] at e_1157_10
  have hr := e_1157_10
  linear_combination hr

theorem publicBatchWrapper86_f19398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 47) = a (.wire 87 19) * a (.virt 16996) := by
  have c71319 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71320 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71321 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1157_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_11
  simp only [← c71319, ← c71320, ← c71321] at e_1157_11
  have hr := e_1157_11
  linear_combination hr

theorem publicBatchWrapper86_f19399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 51) = a (.wire 87 19) * a (.virt 16997) := by
  have c71322 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71323 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71324 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1157_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_12
  simp only [← c71322, ← c71323, ← c71324] at e_1157_12
  have hr := e_1157_12
  linear_combination hr

theorem publicBatchWrapper86_f19400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 55) = a (.wire 87 19) * a (.virt 16998) := by
  have c71325 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71326 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71327 := (publicBatchWrapper86_copies2228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1157_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_13
  simp only [← c71325, ← c71326, ← c71327] at e_1157_13
  have hr := e_1157_13
  linear_combination hr

theorem publicBatchWrapper86_f19401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 59) = a (.wire 87 19) * a (.virt 16999) := by
  have c71328 := (publicBatchWrapper86_copies2229 a h).1
  have c71329 := (publicBatchWrapper86_copies2229 a h).2.1
  have c71330 := (publicBatchWrapper86_copies2229 a h).2.2.1
  have e_1157_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_14
  simp only [← c71328, ← c71329, ← c71330] at e_1157_14
  have hr := e_1157_14
  linear_combination hr

theorem publicBatchWrapper86_f19402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 63) = a (.wire 87 19) * a (.virt 17000) := by
  have c71331 := (publicBatchWrapper86_copies2229 a h).2.2.2.1
  have c71332 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.1
  have c71333 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.1
  have e_1157_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_15
  simp only [← c71331, ← c71332, ← c71333] at e_1157_15
  have hr := e_1157_15
  linear_combination hr

theorem publicBatchWrapper86_f19403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 67) = a (.wire 87 19) * a (.virt 17001) := by
  have c71334 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.1
  have c71335 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.1
  have c71336 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.1
  have e_1157_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_16
  simp only [← c71334, ← c71335, ← c71336] at e_1157_16
  have hr := e_1157_16
  linear_combination hr

theorem publicBatchWrapper86_f19404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 71) = a (.wire 87 55) * a (.virt 17170) := by
  have c71337 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.1
  have c71338 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.1
  have c71339 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1157_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_17
  simp only [← c71337, ← c71338, ← c71339] at e_1157_17
  have hr := e_1157_17
  linear_combination hr

theorem publicBatchWrapper86_f19405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 75) = a (.wire 87 55) * a (.virt 17171) := by
  have c71340 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71341 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71342 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1157_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_18
  simp only [← c71340, ← c71341, ← c71342] at e_1157_18
  have hr := e_1157_18
  linear_combination hr

theorem publicBatchWrapper86_f19406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1157 79) = a (.wire 87 55) * a (.virt 17172) := by
  have c71343 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71344 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71345 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1157_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1157 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1157_19
  simp only [← c71343, ← c71344, ← c71345] at e_1157_19
  have hr := e_1157_19
  linear_combination hr

theorem publicBatchWrapper86_f19407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 3) = a (.wire 87 55) * a (.virt 17173) := by
  have c71346 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71347 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71348 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1158_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_0
  simp only [← c71346, ← c71347, ← c71348] at e_1158_0
  have hr := e_1158_0
  linear_combination hr

theorem publicBatchWrapper86_f19408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 7) = a (.wire 87 55) * a (.virt 17174) := by
  have c71349 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71350 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71351 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1158_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_1
  simp only [← c71349, ← c71350, ← c71351] at e_1158_1
  have hr := e_1158_1
  linear_combination hr

theorem publicBatchWrapper86_f19409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 11) = a (.wire 87 55) * a (.virt 17175) := by
  have c71352 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71353 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71354 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1158_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_2
  simp only [← c71352, ← c71353, ← c71354] at e_1158_2
  have hr := e_1158_2
  linear_combination hr

theorem publicBatchWrapper86_f19410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 15) = a (.wire 87 55) * a (.virt 17176) := by
  have c71355 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71356 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71357 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1158_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_3
  simp only [← c71355, ← c71356, ← c71357] at e_1158_3
  have hr := e_1158_3
  linear_combination hr

theorem publicBatchWrapper86_f19411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 19) = a (.wire 87 55) * a (.virt 17177) := by
  have c71358 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71359 := (publicBatchWrapper86_copies2229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c71360 := (publicBatchWrapper86_copies2230 a h).1
  have e_1158_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_4
  simp only [← c71358, ← c71359, ← c71360] at e_1158_4
  have hr := e_1158_4
  linear_combination hr

theorem publicBatchWrapper86_f19412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 23) = a (.wire 87 55) * a (.virt 17178) := by
  have c71361 := (publicBatchWrapper86_copies2230 a h).2.1
  have c71362 := (publicBatchWrapper86_copies2230 a h).2.2.1
  have c71363 := (publicBatchWrapper86_copies2230 a h).2.2.2.1
  have e_1158_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_5
  simp only [← c71361, ← c71362, ← c71363] at e_1158_5
  have hr := e_1158_5
  linear_combination hr

theorem publicBatchWrapper86_f19413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 27) = a (.wire 87 55) * a (.virt 17179) := by
  have c71364 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.1
  have c71365 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.1
  have c71366 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.1
  have e_1158_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_6
  simp only [← c71364, ← c71365, ← c71366] at e_1158_6
  have hr := e_1158_6
  linear_combination hr

theorem publicBatchWrapper86_f19414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 31) = a (.wire 87 55) * a (.virt 17180) := by
  have c71367 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.1
  have c71368 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.1
  have c71369 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.1
  have e_1158_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_7
  simp only [← c71367, ← c71368, ← c71369] at e_1158_7
  have hr := e_1158_7
  linear_combination hr

theorem publicBatchWrapper86_f19415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 35) = a (.wire 87 55) * a (.virt 17181) := by
  have c71370 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.1
  have c71371 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c71372 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1158_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_8
  simp only [← c71370, ← c71371, ← c71372] at e_1158_8
  have hr := e_1158_8
  linear_combination hr

theorem publicBatchWrapper86_f19416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 39) = a (.wire 87 55) * a (.virt 17182) := by
  have c71373 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71374 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71375 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1158_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_9
  simp only [← c71373, ← c71374, ← c71375] at e_1158_9
  have hr := e_1158_9
  linear_combination hr

theorem publicBatchWrapper86_f19417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 43) = a (.wire 87 55) * a (.virt 17183) := by
  have c71376 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71377 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71378 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1158_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_10
  simp only [← c71376, ← c71377, ← c71378] at e_1158_10
  have hr := e_1158_10
  linear_combination hr

theorem publicBatchWrapper86_f19418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 47) = a (.wire 87 55) * a (.virt 17184) := by
  have c71379 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71380 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71381 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1158_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_11
  simp only [← c71379, ← c71380, ← c71381] at e_1158_11
  have hr := e_1158_11
  linear_combination hr

theorem publicBatchWrapper86_f19419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 51) = a (.wire 87 55) * a (.virt 17185) := by
  have c71382 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71383 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71384 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1158_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_12
  simp only [← c71382, ← c71383, ← c71384] at e_1158_12
  have hr := e_1158_12
  linear_combination hr

theorem publicBatchWrapper86_f19420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 55) = a (.wire 87 55) * a (.virt 17186) := by
  have c71385 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71386 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71387 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1158_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_13
  simp only [← c71385, ← c71386, ← c71387] at e_1158_13
  have hr := e_1158_13
  linear_combination hr

theorem publicBatchWrapper86_f19421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 59) = a (.wire 87 55) * a (.virt 17187) := by
  have c71388 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71389 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71390 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1158_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_14
  simp only [← c71388, ← c71389, ← c71390] at e_1158_14
  have hr := e_1158_14
  linear_combination hr

theorem publicBatchWrapper86_f19422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 63) = a (.wire 87 55) * a (.virt 17188) := by
  have c71391 := (publicBatchWrapper86_copies2230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c71392 := (publicBatchWrapper86_copies2231 a h).1
  have c71393 := (publicBatchWrapper86_copies2231 a h).2.1
  have e_1158_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_15
  simp only [← c71391, ← c71392, ← c71393] at e_1158_15
  have hr := e_1158_15
  linear_combination hr

theorem publicBatchWrapper86_f19423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 67) = a (.wire 87 55) * a (.virt 17189) := by
  have c71394 := (publicBatchWrapper86_copies2231 a h).2.2.1
  have c71395 := (publicBatchWrapper86_copies2231 a h).2.2.2.1
  have c71396 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.1
  have e_1158_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_16
  simp only [← c71394, ← c71395, ← c71396] at e_1158_16
  have hr := e_1158_16
  linear_combination hr

theorem publicBatchWrapper86_f19424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 71) = a (.wire 87 55) * a (.virt 17190) := by
  have c71397 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.1
  have c71398 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.1
  have c71399 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.1
  have e_1158_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_17
  simp only [← c71397, ← c71398, ← c71399] at e_1158_17
  have hr := e_1158_17
  linear_combination hr

theorem publicBatchWrapper86_f19425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 75) = a (.wire 87 55) * a (.virt 17191) := by
  have c71400 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.1
  have c71401 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.1
  have c71402 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1158_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_18
  simp only [← c71400, ← c71401, ← c71402] at e_1158_18
  have hr := e_1158_18
  linear_combination hr

theorem publicBatchWrapper86_f19426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1158 79) = a (.wire 87 55) * a (.virt 17192) := by
  have c71403 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c71404 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71405 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1158_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1158 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1158_19
  simp only [← c71403, ← c71404, ← c71405] at e_1158_19
  have hr := e_1158_19
  linear_combination hr

theorem publicBatchWrapper86_f19427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1159 3) = a (.wire 87 55) * a (.virt 17193) := by
  have c71406 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71407 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71408 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1159_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1159_0
  simp only [← c71406, ← c71407, ← c71408] at e_1159_0
  have hr := e_1159_0
  linear_combination hr

theorem publicBatchWrapper86_f19428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1159 7) = a (.wire 87 55) * a (.virt 17194) := by
  have c71409 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71410 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71411 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1159_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1159_1
  simp only [← c71409, ← c71410, ← c71411] at e_1159_1
  have hr := e_1159_1
  linear_combination hr

theorem publicBatchWrapper86_f19429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1159 11) = a (.wire 87 55) * a (.virt 17195) := by
  have c71412 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71413 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71414 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1159_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1159_2
  simp only [← c71412, ← c71413, ← c71414] at e_1159_2
  have hr := e_1159_2
  linear_combination hr

theorem publicBatchWrapper86_f19430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1159 15) = a (.wire 87 55) * a (.virt 17196) := by
  have c71415 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71416 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71417 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1159_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1159_3
  simp only [← c71415, ← c71416, ← c71417] at e_1159_3
  have hr := e_1159_3
  linear_combination hr

theorem publicBatchWrapper86_f19431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1159 19) = a (.wire 87 55) * a (.virt 17197) := by
  have c71418 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71419 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71420 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1159_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1159_4
  simp only [← c71418, ← c71419, ← c71420] at e_1159_4
  have hr := e_1159_4
  linear_combination hr

theorem publicBatchWrapper86_f19432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1159 23) = a (.wire 87 55) * a (.virt 17198) := by
  have c71421 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71422 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c71423 := (publicBatchWrapper86_copies2231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1159_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1159_5
  simp only [← c71421, ← c71422, ← c71423] at e_1159_5
  have hr := e_1159_5
  linear_combination hr

theorem publicBatchWrapper86_f19433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1159 27) = a (.wire 87 55) * a (.virt 17199) := by
  have c71424 := (publicBatchWrapper86_copies2232 a h).1
  have c71425 := (publicBatchWrapper86_copies2232 a h).2.1
  have c71426 := (publicBatchWrapper86_copies2232 a h).2.2.1
  have e_1159_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1159_6
  simp only [← c71424, ← c71425, ← c71426] at e_1159_6
  have hr := e_1159_6
  linear_combination hr

theorem publicBatchWrapper86_f19434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1159 31) = a (.wire 87 55) * a (.virt 17200) := by
  have c71427 := (publicBatchWrapper86_copies2232 a h).2.2.2.1
  have c71428 := (publicBatchWrapper86_copies2232 a h).2.2.2.2.1
  have c71429 := (publicBatchWrapper86_copies2232 a h).2.2.2.2.2.1
  have e_1159_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1159_7
  simp only [← c71427, ← c71428, ← c71429] at e_1159_7
  have hr := e_1159_7
  linear_combination hr

theorem publicBatchWrapper86_f19435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1159 35) = a (.wire 87 55) * a (.virt 17201) := by
  have c71430 := (publicBatchWrapper86_copies2232 a h).2.2.2.2.2.2.1
  have c71431 := (publicBatchWrapper86_copies2232 a h).2.2.2.2.2.2.2.1
  have c71432 := (publicBatchWrapper86_copies2232 a h).2.2.2.2.2.2.2.2
  have e_1159_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1159 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1159_8
  simp only [← c71430, ← c71431, ← c71432] at e_1159_8
  have hr := e_1159_8
  linear_combination hr

end Plonky2Spec.Generated
